# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Spectra and spectrograms of a run's VTKHDF output: ``vaspx-create-spectrum`` and
``vaspx-create-spectrograms-chromagrams``. h5py only, no dolfinx.

The sample points are chosen once, from the geometry and cell tags of the first file and before any data is read,
and stored as coordinates in the output folder, so that every tool and every later run uses the same points. Each
tool matches them to the points of each file it reads (whose order depends on the partition of the run that wrote
it), and reads only their rows at each step.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.spatial import cKDTree

from vasp.postprocessing.fsi_run import add_run_arguments, add_time_arguments, read_parameters, resolve_run_paths
from vasp.postprocessing.postprocessing_h5py import spectrograms as spec
from vasp.postprocessing.postprocessing_h5py.create_spectrograms_chromagrams import create_spectrogram_composite
from vasp.postprocessing.postprocessing_h5py.create_spectrum import create_spectrum
from vasp.postprocessing.vtkhdf import Step, VTKHDFFile, match_points, select_steps, time_series

# Point data of each quantity in fsi.vtkhdf; wss is the cell data of vaspx-compute-hemo's wss.vtkhdf
FIELDS = {"d": "displacement", "v": "velocity", "p": "pressure", "wss": "WSS"}
WSS_NAME = "wss.vtkhdf"
# Default color range (log scale) of the spectrogram of each quantity, as in the legacy tools
COLOR_RANGE = {"d": (-42, -30), "v": (-20, -7), "p": (-5, 5), "wss": (-18, 0)}


@dataclass
class SpectralData:
    """Sampled time series, one row per sample (and component), for the legacy spectral functions."""

    df: pd.DataFrame
    name: str  # quantity, component and sampling, for file names
    start_t: float
    end_t: float  # start_t + number of steps * time step, so that the legacy functions get the sampling rate right


def cell_tag_nodes(path: str | Path, tags: Sequence[int], block: str = "mesh_domains",
                   name: str = "domains") -> npt.NDArray[np.int64]:
    """The points (indices into ``path``'s points) of the cells with one of ``tags``."""
    with VTKHDFFile(path, block) as f:
        offsets, connectivity, _ = f.cells()
        values = f.read_cell_data(name, 0).ravel()
    tag_of_entry = np.repeat(values, np.diff(offsets))
    return np.unique(connectivity[np.isin(tag_of_entry, tags)])


def cell_midpoints(f: VTKHDFFile) -> npt.NDArray[np.float64]:
    """Midpoint of each triangle of ``f``: the mean of its corners, the first three points of each cell."""
    offsets, connectivity, _ = f.cells()
    return f.points()[connectivity[offsets[:-1, None] - offsets[0] + np.arange(3)]].mean(axis=1)


def in_region(coords: npt.NDArray[np.floating], sampling_region: str | None,
              fsi_region: Sequence[float] | None) -> npt.NDArray[np.bool_]:
    """Which of ``coords`` are in the sampling region (all for ``domain`` and None)."""
    mask = np.zeros(len(coords), dtype=bool)
    if sampling_region is None:
        mask[:] = True
    elif sampling_region == "sphere":
        if fsi_region is None or len(fsi_region) != 4:
            raise ValueError("--sampling-region sphere needs --fsi-region x y z r")
        mask[spec.find_points_in_sphere(np.array(fsi_region[:3]), fsi_region[3], coords)] = True
    elif sampling_region == "box":
        if fsi_region is None or len(fsi_region) != 6:
            raise ValueError("--sampling-region box needs --fsi-region x_min x_max y_min y_max z_min z_max")
        x_min, x_max, y_min, y_max, z_min, z_max = fsi_region
        mask[spec.find_points_in_box(x_min, x_max, y_min, y_max, z_min, z_max, coords)] = True
    elif sampling_region == "domain":
        mask[:] = True
    else:
        raise ValueError(f"Unknown sampling region '{sampling_region}': use sphere, domain or box")
    return mask


def sample_set(quantity: str, interface_only: bool) -> str:
    """The points a quantity is sampled at: wall triangles, the interface, the solid or the fluid."""
    if quantity == "wss":
        return "wall"
    if interface_only:
        return "interface"
    return "solid" if quantity == "d" else "fluid"


def candidate_points(path: str | Path, points_set: str, sampling_region: str | None,
                     fsi_region: Sequence[float] | None,
                     fluid_tags: Sequence[int], solid_tags: Sequence[int], tags_block: str = "mesh_domains",
                     tags_name: str = "domains") -> npt.NDArray[np.float64]:
    """Coordinates of the points of ``points_set`` in the sampling region (everywhere for None), in the file
    ``path``. For the wall, the
    midpoints of the triangles of a ``wss.vtkhdf``; otherwise the nodes of the cells tagged ``fluid_tags`` and/or
    ``solid_tags``, from the cell tags ``tags_name`` of block ``tags_block``."""
    if points_set == "wall":
        if sampling_region == "domain":
            raise ValueError("The wall has no domains: use --sampling-region sphere or box for wss")
        with VTKHDFFile(path) as f:
            coords = cell_midpoints(f)
        return coords[in_region(coords, sampling_region, fsi_region)]
    with VTKHDFFile(path) as f:
        coords = f.points()
    fluid = cell_tag_nodes(path, fluid_tags, tags_block, tags_name)
    solid = cell_tag_nodes(path, solid_tags, tags_block, tags_name)
    nodes = {"fluid": fluid, "solid": solid, "interface": np.intersect1d(fluid, solid)}[points_set]
    return coords[nodes[in_region(coords[nodes], sampling_region, fsi_region)]]


def choose_samples(candidates: npt.NDArray[np.float64], sampling_method: str, n_samples: int, seed: int,
                   points: Sequence[float] | None = None) -> npt.NDArray[np.float64]:
    """``n_samples`` of the ``candidates`` drawn without replacement (RandomPoint; the same for any order of the
    candidates), or the candidate nearest each of ``points`` (PointList, x y z of each point). Each point is
    logged with the candidate it snaps to, with a warning if that is far compared with the spacing of the
    candidates there (the point may be outside the domain)."""
    if len(candidates) == 0:
        raise ValueError("No points in the sampling region")
    if sampling_method == "RandomPoint":
        if n_samples > len(candidates):
            logging.warning(f"Only {len(candidates)} points in the region, fewer than --n-samples {n_samples}")
        # Draw from the candidates sorted by coordinates, not in the order of the file, which depends on the
        # partition of the run that wrote it, so that a seed picks the same points of a mesh on any number of ranks
        candidates = candidates[np.lexsort(candidates.T[::-1])]
        chosen = np.random.default_rng(seed).choice(len(candidates), min(n_samples, len(candidates)), replace=False)
        return candidates[np.sort(chosen)]
    if sampling_method == "PointList":
        if not points or len(points) % 3:
            raise ValueError("PointList sampling needs --points with x y z of each point")
        xyz = np.reshape(points, (-1, 3))
        tree = cKDTree(candidates)
        distance, nearest = tree.query(xyz)
        # The local mesh size: the distance from each chosen candidate to its nearest other candidate
        spacing = tree.query(candidates[nearest], k=2)[0][:, 1] if len(candidates) > 1 else np.full(len(xyz), np.inf)
        for point, chosen, d, h in zip(xyz, candidates[nearest], distance, spacing):
            logging.info(f"--- Point {point} sampled at {chosen}, {d:.3g} away")
            if d > 2 * h:
                logging.warning(f"--- Point {point} is {d:.3g} from the nearest sampled point {chosen}, more than "
                                f"twice the spacing of the points there ({h:.3g}): is it outside the domain?")
        return candidates[nearest]
    raise ValueError(f"Unknown sampling method '{sampling_method}': use RandomPoint or PointList")


def load_or_choose_samples(path: Path, options: dict[str, Any], choose) -> npt.NDArray[np.float64]:
    """The sample coordinates stored at ``path`` if they were chosen with ``options``; otherwise ``choose()``,
    stored there with ``options``."""
    if path.exists():
        with np.load(path) as data:
            if json.loads(str(data["options"])) == options:
                logging.info(f"--- Using the samples in {path}")
                return data["coords"]
        logging.warning(f"--- {path} was made with other options: choosing samples again")
    coords = choose()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, coords=coords, options=json.dumps(options))
    return coords


def read_samples(files: Sequence[VTKHDFFile], steps: Sequence[Step], coords: npt.NDArray[np.floating], name: str,
                 cell_data: bool = False) -> npt.NDArray[np.float64]:
    """Values of ``name`` at the points ``coords`` (cell midpoints if ``cell_data``) at ``steps``, of shape
    (samples, steps, components). The points are matched once in each file, and only their rows are read."""
    rows: dict[int, npt.NDArray[np.int64]] = {}
    values = None
    for k, step in enumerate(steps):
        f = files[step.file]
        if step.file not in rows:
            rows[step.file] = match_points(coords, cell_midpoints(f) if cell_data else f.points())
        read = f.read_cell_data if cell_data else f.read_point_data
        step_values = read(name, step.index, rows[step.file])
        if values is None:
            values = np.empty((len(coords), len(steps), step_values.shape[1]))
        values[:, k] = step_values
    assert values is not None
    return values


def sampling_window(steps: Sequence[Step]) -> tuple[float, float]:
    """Start and end of the window of equally spaced ``steps``: first time and first time + steps * time step."""
    times = np.array([s.time for s in steps])
    if len(times) < 2:
        raise ValueError(f"{len(times)} steps selected: spectra need more")
    dt = np.diff(times)
    if not np.allclose(dt, dt.mean(), rtol=1e-6, atol=0):
        raise ValueError(f"The selected steps are not equally spaced (time step {dt.min():.6g} to {dt.max():.6g}): "
                         "pick a window, or a stride, with a constant time step")
    return float(times[0]), float(times[0] + len(times) * dt.mean())


def component_frame(values: npt.NDArray[np.float64], component: str) -> pd.DataFrame:
    """Rows of the samples for ``component``: x, y, z, mag, or all (the x, then the y, then the z rows). A scalar
    has mag only, also with all."""
    if values.shape[2] == 1:
        if component not in {"all", "mag"}:
            raise ValueError(f"A scalar has no component '{component}': use 'mag' or 'all'")
        return pd.DataFrame(values[:, :, 0])
    if component == "mag":
        return pd.DataFrame(np.linalg.norm(values, axis=2))
    if component == "all":
        return pd.DataFrame(np.concatenate([values[:, :, i] for i in range(3)]))
    if component in {"x", "y", "z"}:
        return pd.DataFrame(values[:, :, "xyz".index(component)])
    raise ValueError(f"Unknown component '{component}': use x, y, z, mag or all")


def spectral_data(inputs: Sequence[str | Path], samples_path: Path, quantity: str, component: str = "all",
                  start: float | None = None, end: float | None = None, stride: int = 1,
                  sampling_region: str | None = "sphere", fsi_region: Sequence[float] | None = None,
                  fluid_tags: Sequence[int] = (1,), solid_tags: Sequence[int] = (2,), interface_only: bool = False,
                  sampling_method: str = "RandomPoint", n_samples: int = 1000, seed: int = 0,
                  points: Sequence[float] | None = None, field: str | None = None, tags_block: str = "mesh_domains",
                  tags_name: str = "domains") -> SpectralData:
    """The samples of ``quantity`` in the files ``inputs`` (in time order), for the spectral functions.

    The sample coordinates are read from ``samples_path`` if they were chosen there with the same options, and
    are otherwise chosen from the first file and stored there. ``field``, ``tags_block`` and ``tags_name`` override
    the names in the file (for output written by older io4dolfinx versions)."""
    if quantity not in FIELDS:
        raise ValueError(f"Unknown quantity '{quantity}': use {', '.join(FIELDS)}")
    points_set = sample_set(quantity, interface_only)
    if sampling_method == "PointList":
        # The points nearest the given ones in the whole domain: the sampling region and random draw do not apply
        sampling_region, fsi_region, n_samples, seed = None, None, 0, 0
    options = dict(points=points_set, sampling_region=sampling_region,
                   fsi_region=None if fsi_region is None else [float(x) for x in fsi_region],
                   fluid_tags=[int(t) for t in fluid_tags], solid_tags=[int(t) for t in solid_tags],
                   sampling_method=sampling_method, n_samples=int(n_samples), seed=int(seed),
                   point_list=None if points is None else [float(x) for x in points])

    def choose():
        candidates = candidate_points(inputs[0], points_set, sampling_region, fsi_region, fluid_tags, solid_tags,
                                      tags_block, tags_name)
        return choose_samples(candidates, sampling_method, n_samples, seed, points)

    coords = load_or_choose_samples(samples_path, options, choose)
    files = [VTKHDFFile(p) for p in inputs]
    try:
        steps = select_steps(time_series(files), start, end, stride)
        start_t, end_t = sampling_window(steps)
        logging.info(f"--- Reading {len(coords)} samples at {len(steps)} steps from {start_t:.6g} s")
        values = read_samples(files, steps, coords, field or FIELDS[quantity], cell_data=quantity == "wss")
    finally:
        for f in files:
            f.close()
    if values.shape[2] == 1 or (quantity == "wss" and component == "all"):
        # The WSS is sampled as its magnitude, as in the legacy tool, unless a component is asked for
        component = "mag" if component == "all" else component
    df = component_frame(values, component)
    name = f"{quantity}_{component}_n_samples_{len(coords)}" if sampling_method == "RandomPoint" \
        else f"{quantity}_{component}_points_{len(coords)}"
    return SpectralData(df, name, start_t, end_t)


def parse_arguments(argv: Sequence[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    add_run_arguments(parser)
    add_time_arguments(parser)
    parser.add_argument("-q", "--quantity", default="v", choices=list(FIELDS),
                        help="d (displacement, sampled in the solid), v (velocity) or p (pressure, both sampled in "
                             f"the fluid), or wss (wall shear stress, from <output>/{WSS_NAME} of vaspx-compute-hemo)")
    parser.add_argument("--wss-input", type=Path, nargs="+",
                        help=f"WSS files in time order (default <output>/{WSS_NAME})")
    parser.add_argument("--component", default="all",
                        help="x, y, z, mag (magnitude) or all (x, y and z together); p has mag only, and wss is "
                             "sampled as its magnitude with all, as in the legacy tool")
    parser.add_argument("--sampling-region", default="sphere", choices=["sphere", "domain", "box"],
                        help="sample in a sphere, in the cells of the sampling domain ids, or in a box (RandomPoint "
                             "only)")
    parser.add_argument("--fsi-region", type=float, nargs="+",
                        help="sphere: x y z r; box: x_min x_max y_min y_max z_min z_max")
    parser.add_argument("--fluid-sampling-domain-id", type=int, nargs="+",
                        help="cell tags of the fluid to sample (default: the fluid tag of parameters.json)")
    parser.add_argument("--solid-sampling-domain-id", type=int, nargs="+",
                        help="cell tags of the solid to sample (default: the solid tags of parameters.json)")
    parser.add_argument("--interface-only", action="store_true",
                        help="sample the fluid-solid interface only")
    parser.add_argument("--sampling-method", default="RandomPoint", choices=["RandomPoint", "PointList"],
                        help="random points of the region, or the points of the domain (fluid, solid, interface "
                             "or wall) nearest --points, whatever the region")
    parser.add_argument("--n-samples", type=int, default=1000, help="number of random points")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random points")
    parser.add_argument("--points", type=float, nargs="+", help="x y z of each point, for PointList")
    parser.add_argument("--samples", type=Path,
                        help="file of the sample coordinates, shared by the tools (default "
                             "<output>/spectral_samples_<fluid|solid|interface|wall>.npz)")
    parser.add_argument("--lowcut", type=float, default=25, help="cutoff frequency [Hz] of the high-pass filter")
    parser.add_argument("--ylim", type=float, default=800, help="highest frequency [Hz] shown")
    parser.add_argument("--overlap-frac", type=float, default=0.75, help="overlap of adjacent windows")
    parser.add_argument("--window", default="blackmanharris", help="window function (scipy.signal.windows)")
    parser.add_argument("--num-windows-per-sec", type=float, default=4, help="windows per second")
    parser.add_argument("--min-color", type=float, help="lower end of the color range (log scale)")
    parser.add_argument("--max-color", type=float, help="upper end of the color range (log scale)")
    parser.add_argument("--log-level", type=int, default=20, help="log level (default 20, INFO)")
    args = parser.parse_args(argv)
    low, high = COLOR_RANGE[args.quantity]
    args.min_color = low if args.min_color is None else args.min_color
    args.max_color = high if args.max_color is None else args.max_color
    return args


def read_arguments_data(args: argparse.Namespace) -> tuple[SpectralData, Path, str]:
    """The sampled data, the image folder and the case name of the parsed arguments."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    paths = resolve_run_paths(args)
    fluid_tags, solid_tags = args.fluid_sampling_domain_id, args.solid_sampling_domain_id
    if args.quantity == "wss":
        inputs = args.wss_input or [paths.output / WSS_NAME]
    else:
        inputs = paths.inputs
        if fluid_tags is None or solid_tags is None:
            prm = read_parameters(paths.parameters)
            fluid_tags = fluid_tags or [prm.fluid_tag]
            solid_tags = solid_tags or prm.solid_tags
    points_set = sample_set(args.quantity, args.interface_only)
    samples_path = args.samples or paths.output / f"spectral_samples_{points_set}.npz"
    data = spectral_data(inputs, samples_path, args.quantity, args.component, args.start_time, args.end_time,
                         args.stride, args.sampling_region, args.fsi_region, fluid_tags or [], solid_tags or [],
                         args.interface_only, args.sampling_method, args.n_samples, args.seed, args.points)
    image_folder = paths.output / "spectrograms"
    image_folder.mkdir(parents=True, exist_ok=True)
    return data, image_folder, Path(paths.inputs[0]).resolve().parent.name


def main_spectrum(argv: Sequence[str] | None = None) -> None:
    """vaspx-create-spectrum: the power spectrum of the samples."""
    args = parse_arguments(argv, "Power spectrum of a quantity sampled in a region of a run (VTKHDF output).")
    data, image_folder, case_name = read_arguments_data(args)
    create_spectrum(case_name, data.name, data.df, data.start_t, data.end_t, args.num_windows_per_sec,
                    args.overlap_frac, args.window, args.lowcut, args.min_color, args.max_color, image_folder)


def main_spectrograms(argv: Sequence[str] | None = None) -> None:
    """vaspx-create-spectrograms-chromagrams: spectrogram, chromagram and spectral bandness index of the
    samples."""
    args = parse_arguments(argv, "Spectrogram, chromagram and spectral bandness index of a quantity sampled in a "
                                 "region of a run (VTKHDF output).")
    data, image_folder, case_name = read_arguments_data(args)
    create_spectrogram_composite(case_name, data.name, data.df, data.start_t, data.end_t, args.num_windows_per_sec,
                                 args.overlap_frac, args.window, args.lowcut, args.min_color, args.max_color,
                                 image_folder, ylim=args.ylim)
    if args.sampling_method == "PointList":
        spec.sonify_point(case_name, data.name, data.df, data.start_t, data.end_t, args.overlap_frac, args.lowcut,
                          str(image_folder))
