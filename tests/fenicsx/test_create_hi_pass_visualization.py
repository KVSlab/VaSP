# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Tests of vaspx-create-hi-pass-viz, on a run of two tones written by io4dolfinx on the cylinder mesh."""
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from mpi4py import MPI

from vasp.postprocessing.postprocessing_fenicsx.compute_stress_strain import compute_stress_strain
from vasp.postprocessing.postprocessing_fenicsx.create_hi_pass_visualization import (
    create_hi_pass_visualization, main)
from vasp.postprocessing.temporal_filter import Band, design_filter, filter_series, moving_rms
from vasp.postprocessing.vtkhdf import VTKHDFFile

DT = 0.001
NUM_STEPS = 300
SLOW, FAST = 10.0, 150.0  # Hz; FAST has amplitude 0.1
DIRECTION = np.array([1.0, 0.5, 0.25])
MIDDLE = slice(100, 200)  # steps away from the edge transients


def amplitude(x: np.ndarray) -> np.ndarray:
    return 1 + 1e3 * np.abs(x[:, 0])


def tones(x: np.ndarray, t: float, slow: bool = True, fast: bool = True) -> np.ndarray:
    return amplitude(x) * (slow * np.sin(2 * np.pi * SLOW * t) + fast * 0.1 * np.sin(2 * np.pi * FAST * t))


@pytest.fixture(scope="module")
def tone_run(cylinder_run, tmp_path_factory) -> Path:
    """A run folder on the mesh and tags of ``cylinder_run``, with two tones in every field."""
    import dolfinx
    import io4dolfinx
    import scifem.mesh

    comm = MPI.COMM_WORLD
    folder = Path(comm.bcast(str(tmp_path_factory.mktemp("tone_run")), root=0))
    source = cylinder_run / "fsi.vtkhdf"
    mesh = io4dolfinx.read_mesh(source, comm, backend="vtkhdf", time=0.001)
    tags = {name: io4dolfinx.read_meshtags(source, mesh, name, backend="vtkhdf") for name in ("domains", "boundaries")}
    if comm.rank == 0:
        shutil.copy(cylinder_run / "parameters.json", folder)
    comm.barrier()
    path = folder / "fsi.vtkhdf"
    io4dolfinx.write_mesh(path, mesh, time=DT, backend="vtkhdf")
    for name, meshtags in tags.items():
        io4dolfinx.write_meshtags(path, mesh, meshtags, meshtag_name=name, backend="vtkhdf")
    x = mesh.geometry.x
    # A small displacement keeps the strain of the stress test small
    scale = {"displacement": 1e-6, "velocity": 1.0, "pressure": 1.0}
    functions = {name: dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(
        mesh, 1 if name == "pressure" else 3), name=name) for name in scale}
    for k in range(NUM_STEPS):
        t = (k + 1) * DT
        for name, f in functions.items():
            values = scale[name] * tones(x, t)
            f.x.array[:] = (values if name == "pressure" else np.outer(values, DIRECTION)).ravel()
            io4dolfinx.write_point_data(path, f, time=t, mode=io4dolfinx.FileMode.append, backend_args=None,
                                        backend="vtkhdf")
    comm.barrier()
    return folder


def _read(path: Path, name: str, cells: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Times, points and values (steps, points, components) of point data ``name``; with ``cells``, of cell data,
    with the cell midpoints (mean of the 4 corners) as points."""
    with VTKHDFFile(path) as f:
        if cells:
            offsets, connectivity, _ = f.cells()
            x = f.points()[connectivity[offsets[:-1, None] - offsets[0] + np.arange(4)]].mean(axis=1)
            return f.times, x, np.stack([f.read_cell_data(name, k) for k in range(len(f.times))])
        return f.times, f.points(), np.stack([f.read_point_data(name, k) for k in range(len(f.times))])


def test_high_pass_keeps_the_fast_tone(tone_run, shared_tmp_path):
    """A 25 Hz high-pass leaves the 150 Hz tone of the velocity, whose RMS is its amplitude / sqrt(2)."""
    written = create_hi_pass_visualization([tone_run / "fsi.vtkhdf"], tone_run / "parameters.json", shared_tmp_path,
                                           quantity="v", bands=[Band(25, np.inf)], amplitude=True, window=20)
    assert written == [shared_tmp_path / "hi_pass" / "velocity_25_to_inf.vtkhdf"]
    times, x, v = _read(written[0], "velocity")
    assert len(times) == NUM_STEPS
    expected = np.stack([np.outer(tones(x, t, slow=False), DIRECTION) for t in times])
    np.testing.assert_allclose(v[MIDDLE], expected[MIDDLE], atol=5e-3 * np.abs(expected).max())
    # Only the fluid: the solid nodes have no velocity in the output
    with VTKHDFFile(tone_run / "fsi.vtkhdf") as run:
        assert 0 < len(x) < len(run.points())

    _, _, rms = _read(written[0], "velocity_amplitude")
    _, _, magnitude = _read(written[0], "velocity_amplitude_magnitude")
    exact = 0.1 / np.sqrt(2) * amplitude(x)
    np.testing.assert_allclose(rms[MIDDLE], np.broadcast_to(np.outer(exact, DIRECTION), rms[MIDDLE].shape),
                               rtol=1e-2)
    exact_magnitude = exact * np.linalg.norm(DIRECTION)
    np.testing.assert_allclose(magnitude[MIDDLE, :, 0],
                               np.broadcast_to(exact_magnitude, magnitude[MIDDLE, :, 0].shape), rtol=1e-2)
    # The columns of the legacy tool, whose composite spectrogram plots column 10, then the node's position
    csv = np.genfromtxt(written[0].with_name("velocity_25_to_inf_amplitude.csv"), delimiter=",")
    assert csv.shape == (NUM_STEPS, 16)
    np.testing.assert_allclose(csv[:, 0], times)
    np.testing.assert_allclose(csv[:, 3], magnitude[:, :, 0].max(axis=1))  # maximum
    np.testing.assert_allclose(csv[:, 5], np.median(magnitude[:, :, 0], axis=1))  # median
    np.testing.assert_allclose(csv[:, 10], np.percentile(magnitude[:, :, 0], 99, axis=1))
    # The node of largest amplitude, by its row in the run's file and its position
    with VTKHDFFile(tone_run / "fsi.vtkhdf") as run:
        np.testing.assert_array_equal(run.points()[csv[:, 12].astype(int)], csv[:, 13:16])
    largest = [np.flatnonzero(np.all(x == c, axis=1))[0] for c in csv[:, 13:16]]
    np.testing.assert_array_equal(magnitude[np.arange(NUM_STEPS), largest, 0], csv[:, 3])


def test_point_traces(tone_run, shared_tmp_path):
    """--points: the fluid node nearest each point, with the raw and filtered velocity and the amplitude there."""
    points = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]  # inside the cylinder, and far outside it
    [path] = create_hi_pass_visualization([tone_run / "fsi.vtkhdf"], tone_run / "parameters.json", shared_tmp_path,
                                          quantity="v", bands=[Band(25, np.inf)], amplitude=True, window=20,
                                          points=points)
    times, x, v = _read(path, "velocity")
    _, _, magnitude = _read(path, "velocity_amplitude_magnitude")
    nodes = np.loadtxt(path.with_name("velocity_points.csv"), delimiter=",", skiprows=1)
    assert nodes.shape == (2, 8)
    np.testing.assert_array_equal(nodes[:, 1:4], points)
    distances = np.linalg.norm(x[None] - np.array(points)[:, None], axis=2)
    np.testing.assert_allclose(nodes[:, 7], distances.min(axis=1))
    for i, node in enumerate(nodes):
        index = np.flatnonzero(np.all(x == node[4:7], axis=1))
        assert len(index) == 1 and distances[i, index[0]] == distances[i].min()
        with open(path.with_name(f"velocity_25_to_inf_point_{i}.csv")) as f:
            assert f.readline().strip() == ",".join(
                ["time"] + [f"velocity{c}" for c in ("_x", "_y", "_z", "_magnitude")]
                + [f"velocity{c}_filtered" for c in ("_x", "_y", "_z", "_magnitude")]
                + ["velocity_amplitude_magnitude"])
        trace = np.loadtxt(path.with_name(f"velocity_25_to_inf_point_{i}.csv"), delimiter=",", skiprows=1)
        np.testing.assert_allclose(trace[:, 0], times)
        raw = np.stack([np.outer(tones(node[None, 4:7], t), DIRECTION)[0] for t in times])
        np.testing.assert_allclose(trace[:, 1:4], raw, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(trace[:, 4], np.linalg.norm(raw, axis=1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(trace[:, 5:8], v[:, index[0]], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(trace[:, 9], magnitude[:, index[0], 0], rtol=1e-12)


def test_pressure_low_pass_and_multiband(tone_run, shared_tmp_path):
    """Pressure is a scalar. One file per band; with multiband, one file for the chained bands."""
    written = create_hi_pass_visualization([tone_run / "fsi.vtkhdf"], tone_run / "parameters.json", shared_tmp_path,
                                           quantity="p", bands=[Band(0, 25), Band(100, 200)], amplitude=True,
                                           points=[0, 0, 0])
    assert [p.name for p in written] == ["pressure_0_to_25.vtkhdf", "pressure_100_to_200.vtkhdf"]
    for path in written:
        with open(path.with_name(f"{path.stem}_point_0.csv")) as f:
            assert f.readline().strip() == "time,pressure,pressure_filtered,pressure_amplitude"
    for path, slow in zip(written, (True, False)):
        times, x, p = _read(path, "pressure")
        expected = np.stack([tones(x, t, slow=slow, fast=not slow) for t in times])
        np.testing.assert_allclose(p[MIDDLE, :, 0], expected[MIDDLE], atol=5e-3 * np.abs(expected).max())
        with h5py.File(path) as f:
            assert sorted(f["VTKHDF/mesh/PointData"]) == ["pressure", "pressure_amplitude"]

    # Stopping 100-200 Hz after a 25 Hz high-pass leaves nothing
    [path] = create_hi_pass_visualization([tone_run / "fsi.vtkhdf"], tone_run / "parameters.json", shared_tmp_path,
                                          quantity="p", bands=[Band(25, np.inf), Band(100, 200, "stop")],
                                          multiband=True)
    assert path.name == "pressure_25_to_inf_stop_100_to_200.vtkhdf"
    _, x, p = _read(path, "pressure")
    assert np.abs(p[MIDDLE]).max() < 5e-3 * amplitude(x).max()


def test_restarted_run(tone_run, shared_tmp_path, permute_points):
    """A run in two files, the second with its points in another order, is filtered as one series."""
    comm = MPI.COMM_WORLD
    source = tone_run / "fsi.vtkhdf"
    later, permuted = shared_tmp_path / "later.vtkhdf", shared_tmp_path / "later_permuted.vtkhdf"
    if comm.rank == 0:
        shutil.copy(source, later)
        with h5py.File(later, "r+") as f:
            f["VTKHDF/Steps/Values"][:] += NUM_STEPS * DT
        permute_points(later, permuted)
    comm.barrier()
    paths = {}
    for name, second in (("same_order", later), ("permuted", permuted)):
        [paths[name]] = create_hi_pass_visualization([source, second], tone_run / "parameters.json",
                                                     shared_tmp_path / name, quantity="d", end=0.45)
    times, x, d = _read(paths["same_order"], "displacement")
    np.testing.assert_allclose(times, (np.arange(450) + 1) * DT)
    _, x_permuted, d_permuted = _read(paths["permuted"], "displacement")
    # Compare by coordinates: the output order follows the mesh partition, which may differ between the runs
    order, order_permuted = np.lexsort(x.T), np.lexsort(x_permuted.T)
    np.testing.assert_array_equal(x_permuted[order_permuted], x[order])
    np.testing.assert_allclose(d_permuted[:, order_permuted], d[:, order], rtol=1e-12, atol=1e-20)


def test_strain_and_stress(tone_run, shared_tmp_path):
    """The strain of the stress tool (one value per cell), filtered: filtering is linear, so the sum over the cells
    of the output is the filtered sum of the input, whatever their order. The principal amplitude is that of the
    RMS tensor, over 50 steps by default. With ``points``, the series of the cell whose midpoint is nearest."""
    output = shared_tmp_path / "postprocessing"
    compute_stress_strain([tone_run / "fsi.vtkhdf"], tone_run / "parameters.json", output, end=0.08, verbose=False)
    [path] = create_hi_pass_visualization([], tone_run / "parameters.json", output, quantity="strain",
                                          bands=[Band(25, np.inf)], amplitude=True, points=[0.0, 0.3, 0.5])
    assert path == output / "hi_pass" / "GreenLagrangeStrain_25_to_inf.vtkhdf"
    _, x_in, strain = _read(output / "stress_strain.vtkhdf", "GreenLagrangeStrain", cells=True)
    times, x, filtered = _read(path, "GreenLagrangeStrain", cells=True)
    assert len(x) == len(x_in)
    assert len(times) == 80 and filtered.shape[2] == 9
    sos = design_filter([Band(25, np.inf)], 1 / DT)
    np.testing.assert_allclose(filtered.sum(axis=1), filter_series(strain.sum(axis=1), sos), rtol=1e-8,
                               atol=1e-8 * np.abs(filtered.sum(axis=1)).max())
    _, _, rms = _read(path, "GreenLagrangeStrain_amplitude", cells=True)
    np.testing.assert_allclose(rms, moving_rms(filtered, 50), rtol=1e-12)  # the default window of strain
    _, _, principal = _read(path, "MaxPrincipalStrain_amplitude", cells=True)
    np.testing.assert_allclose(principal[:, :, 0], np.linalg.eigvalsh(rms.reshape(rms.shape[:2] + (3, 3)))[..., -1],
                               rtol=1e-12, atol=1e-20)
    assert np.abs(filtered).max() > 0
    if MPI.COMM_WORLD.rank == 0:
        node = np.loadtxt(path.parent / "GreenLagrangeStrain_points.csv", delimiter=",", skiprows=1)
        cell = np.argmin(np.linalg.norm(x_in - [0.0, 0.3, 0.5], axis=1))
        np.testing.assert_allclose(node[4:7], x_in[cell], rtol=1e-12)
        trace = np.loadtxt(path.parent / "GreenLagrangeStrain_25_to_inf_point_0.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(trace[:, 1:10], strain[:, cell], rtol=1e-12, atol=1e-20)
        # The cell of largest amplitude, by its row in the stress tool's output and its midpoint
        csv = np.genfromtxt(path.parent / "GreenLagrangeStrain_25_to_inf_amplitude.csv", delimiter=",")
        np.testing.assert_allclose(x_in[csv[:, 12].astype(int)], csv[:, 13:16], rtol=1e-12)
        np.testing.assert_allclose(csv[:, 3], principal[:, :, 0].max(axis=1), rtol=1e-12)


def test_errors(tone_run, shared_tmp_path):
    run, prm = [tone_run / "fsi.vtkhdf"], tone_run / "parameters.json"
    for kwargs, error, match in [(dict(quantity="stress", output=shared_tmp_path / "none"), FileNotFoundError,
                                  "vaspx-compute-stress"),
                                 (dict(quantity="p", end=0.015), ValueError, "too few"),
                                 (dict(quantity="p", end=0.001), ValueError, "filtering needs more"),
                                 (dict(quantity="p", bands=[Band(600, 700)]), ValueError, "Nyquist"),
                                 (dict(quantity="d", domain="wall"), ValueError, "Unknown domain"),
                                 (dict(quantity="strain", domain="solid"), ValueError, "--domain does not apply"),
                                 (dict(quantity="p", points=[0, 0]), ValueError, "x y z"),
                                 (dict(quantity="p", amplitude=True, end=0.25), ValueError, "250 steps"),
                                 (dict(quantity="p", amplitude=True, window=300), ValueError, "shorter")]:
        kwargs.setdefault("output", shared_tmp_path)
        with pytest.raises(error, match=match):
            create_hi_pass_visualization(run, prm, **kwargs)


def test_command_line(tone_run, shared_tmp_path):
    main(["--folder", str(tone_run), "--output", str(shared_tmp_path), "-q", "d", "--bands", "25", "inf", "140",
          "160", "--band-types", "pass", "stop", "--multiband", "--domain", "all", "--points", "0", "0", "0"])
    assert (shared_tmp_path / "hi_pass" / "displacement_25_to_inf_stop_140_to_160.vtkhdf").exists()
    assert (shared_tmp_path / "hi_pass" / "displacement_25_to_inf_stop_140_to_160_point_0.csv").exists()
