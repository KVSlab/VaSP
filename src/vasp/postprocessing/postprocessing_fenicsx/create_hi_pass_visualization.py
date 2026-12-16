# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Simula Research Laboratory
"""Filter a field of an FSI run in time at every node, to show where in the geometry the content of a frequency
band (flow instability, wall vibration) is (``vaspx-create-hi-pass-viz``).

Each node's time series is filtered on its own with a zero-phase Butterworth filter, so the work splits over the
ranks by node: each rank reads its nodes at every selected step, filters them and writes the result. With
``--amplitude``, the moving root-mean-square of the filtered field is written too, with its magnitude (vectors)
or largest eigenvalue (tensors), and the percentiles of that over the nodes at each step go to a CSV file.

The fields are read from the run (``d``, ``v``, ``p``) or from the output of ``vaspx-compute-stress``
(``strain``, ``stress``). Filter transients and the cut-short RMS window make the first and last steps less
reliable: select a window with some margin around the time of interest.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import dolfinx
import io4dolfinx
import numpy as np
import numpy.typing as npt
from mpi4py import MPI

from vasp.postprocessing.fsi_run import add_run_arguments, add_time_arguments, read_parameters, resolve_run_paths
from vasp.postprocessing.postprocessing_fenicsx.compute_stress_strain import OUTPUT_NAME as STRESS_STRAIN_NAME
from vasp.postprocessing.postprocessing_fenicsx.fsi_output import FSIOutput
from vasp.postprocessing.temporal_filter import (Band, design_filter, filter_series, moving_rms, parse_bands,
                                                 sampling_frequency)

OUTPUT_FOLDER = "hi_pass"
PERCENTILES = [0, 1, 2.5, 5, 10, 50, 90, 95, 97.5, 99, 100]


@dataclass(frozen=True)
class Quantity:
    field: str
    value_size: int
    domain: str | None  # default domain of a run field; None for the stress-strain output
    principal: str = ""  # name of the largest eigenvalue, for tensors


QUANTITIES = {
    "d": Quantity("displacement", 3, "solid"),
    "v": Quantity("velocity", 3, "fluid"),
    "p": Quantity("pressure", 1, "fluid"),
    "strain": Quantity("GreenLagrangeStrain", 9, None, "MaxPrincipalStrain"),
    "stress": Quantity("TrueStress", 9, None, "MaxPrincipalStress"),
}


def _domain_mesh(run: FSIOutput, tags: Sequence[int] | None) -> tuple[dolfinx.mesh.Mesh, npt.NDArray[np.int32] | None]:
    """The submesh of the cells with one of ``tags`` and its parent geometry nodes; the whole mesh if None."""
    if tags is None:
        return run.mesh, None
    mesh, tdim = run.mesh, run.mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    tag_of_cell = np.full(num_cells, -1, dtype=np.int64)
    tag_of_cell[run.cell_tags.indices] = run.cell_tags.values
    cells = np.flatnonzero(np.isin(tag_of_cell, tags)).astype(np.int32)
    submesh, _, _, nodes = dolfinx.mesh.create_submesh(mesh, tdim, cells)
    return submesh, nodes


def _magnitude(quantity: Quantity, rms: npt.NDArray[np.float64]) -> tuple[str, npt.NDArray[np.floating]]:
    """The name and values (steps, nodes) of the scalar summary of the RMS amplitude (steps, nodes * size)."""
    if quantity.value_size == 1:
        return f"{quantity.field}_amplitude", rms
    per_node = rms.reshape(rms.shape[0], -1, quantity.value_size)
    if quantity.value_size == 3:
        return f"{quantity.field}_amplitude_magnitude", np.linalg.norm(per_node, axis=2)
    # The largest eigenvalue of the tensor of component amplitudes, as the legacy tool and Yamamoto et al. (2025)
    tensors = per_node.reshape(per_node.shape[:2] + (3, 3))
    return f"{quantity.principal}_amplitude", np.linalg.eigvalsh(tensors)[..., -1]


def create_hi_pass_visualization(inputs: Sequence[str | Path], parameters: str | Path, output: str | Path,
                                 quantity: str = "v", bands: Sequence[Band] = (Band(25, 1000),),
                                 multiband: bool = False, order: int = 5, amplitude: bool = False,
                                 window: int = 250, domain: str | None = None,
                                 stress_strain: str | Path | None = None, start: float | None = None,
                                 end: float | None = None, stride: int = 1,
                                 backend_args: dict[str, Any] | None = None, comm: MPI.Comm = MPI.COMM_WORLD,
                                 verbose: bool = False) -> list[Path]:
    """Write ``<output>/hi_pass/<field>_<band>.vtkhdf`` for each of ``bands``, or one file for all of them
    chained if ``multiband``, with the filtered field at the selected steps. With ``amplitude``, the file also
    holds its moving RMS over ``window`` steps and the magnitude of that, whose percentiles over the nodes at
    each step go to ``<field>_<band>_amplitude.csv``. ``domain`` (fluid, solid or all) is the part of the mesh of
    ``d``, ``v`` and ``p`` (default: solid for d, fluid for v and p). ``strain`` and ``stress`` are read from
    ``stress_strain`` (default ``<output>/stress_strain.vtkhdf``). Returns the paths of the VTKHDF files.
    """
    def log(message: str) -> None:
        if verbose and comm.rank == 0:
            print(message, flush=True)

    tic = time.perf_counter()
    if quantity not in QUANTITIES:
        raise ValueError(f"Unknown quantity '{quantity}'; choose from {list(QUANTITIES)}")
    q = QUANTITIES[quantity]
    output = Path(output)
    if q.domain is None:
        source = Path(stress_strain) if stress_strain is not None else output / STRESS_STRAIN_NAME
        if not source.exists():
            raise FileNotFoundError(f"{source} not found: run vaspx-compute-stress first, or give its output")
        run, tags = FSIOutput([source], comm), None
    else:
        prm = read_parameters(parameters)
        domain = domain or q.domain
        domain_tags = {"fluid": [prm.fluid_tag], "solid": prm.solid_tags, "all": None}
        if domain not in domain_tags:
            raise ValueError(f"Unknown domain '{domain}'; choose from {list(domain_tags)}")
        run, tags = FSIOutput(inputs, comm), domain_tags[domain]
    mesh, nodes = _domain_mesh(run, tags)
    steps = run.select_steps(start, end, stride)
    times = np.array([s.time for s in steps])
    fs = sampling_frequency(times)
    groups = [list(bands)] if multiband else [[b] for b in bands]
    filters = [design_filter(group, fs, order) for group in groups]  # check the bands before reading

    space = run.function_space(q.value_size, mesh)
    u = dolfinx.fem.Function(space, name=q.field)
    data = np.empty((len(steps), len(u.x.array)))
    for k, step in enumerate(steps):
        run.read(q.field, step, u, nodes)
        data[k] = u.x.array
    run.close()
    log(f"Read {len(steps)} steps from t = {times[0]:g} to {times[-1]:g} ({fs:g} Hz) in "
        f"{time.perf_counter() - tic:.2f} s; {comm.allreduce(data.nbytes) / 2**30:.2f} GiB on all ranks")

    folder = output / OUTPUT_FOLDER
    if comm.rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    num_owned = space.dofmap.index_map.size_local
    written = []
    for group, sos in zip(groups, filters):
        tic = time.perf_counter()
        stem = f"{q.field}_{'_'.join(b.name for b in group)}"
        # The last filter may overwrite the input
        filtered = filter_series(data, sos, out=data if sos is filters[-1] else None)
        functions = [(u, filtered)]
        csv_rows = []
        if amplitude:
            rms = moving_rms(filtered, window)
            name, magnitude = _magnitude(q, rms)
            if q.value_size > 1:
                functions.append((dolfinx.fem.Function(space, name=f"{q.field}_amplitude"), rms))
            scalar_space = run.function_space(1, mesh)
            functions.append((dolfinx.fem.Function(scalar_space, name=name), magnitude))
        log(f"{stem}: filtered in {time.perf_counter() - tic:.2f} s")

        tic = time.perf_counter()
        path = folder / f"{stem}.vtkhdf"
        io4dolfinx.write_mesh(path, mesh, time=times[0], backend="vtkhdf", backend_args=backend_args)
        for k, t in enumerate(times):
            for f, values in functions:
                f.x.array[:] = values[k]
                io4dolfinx.write_point_data(path, f, time=t, mode=io4dolfinx.FileMode.append,
                                            backend_args=backend_args, backend="vtkhdf")
            if amplitude:
                owned = comm.gather(magnitude[k, :num_owned], root=0)
                if owned is not None:  # rank 0
                    csv_rows.append([t, *np.percentile(np.concatenate(owned), PERCENTILES)])
        if amplitude and comm.rank == 0:
            header = "time," + ",".join(f"p{p:g}" for p in PERCENTILES)
            np.savetxt(folder / f"{stem}_amplitude.csv", np.array(csv_rows), delimiter=",", header=header,
                       comments="")
        log(f"{stem}: wrote {path} in {time.perf_counter() - tic:.2f} s")
        written.append(path)
    comm.barrier()  # the CSV files of rank 0 are complete when any rank returns
    return written


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_run_arguments(parser)
    add_time_arguments(parser)
    parser.add_argument("-q", "--quantity", choices=list(QUANTITIES), default="v",
                        help="field to filter: displacement, velocity, pressure, or Green-Lagrange strain and "
                             "Cauchy stress from vaspx-compute-stress")
    parser.add_argument("--bands", type=float, nargs="+", default=[25, 1000],
                        help="frequency bands in Hz as pairs: low high [low high ...]. A low of 0 or a high of "
                             "inf (or at least the Nyquist frequency) leaves that side open: a low-pass or "
                             "high-pass filter")
    parser.add_argument("--band-types", choices=["pass", "stop"], nargs="+",
                        help="pass or stop, one per band (default: all pass)")
    parser.add_argument("--multiband", action="store_true",
                        help="chain all bands into one filter and one output file, instead of one per band")
    parser.add_argument("--order", type=int, default=5, help="order of the Butterworth filters")
    parser.add_argument("--amplitude", action="store_true",
                        help="also write the moving RMS amplitude, and its percentiles over the nodes to a CSV")
    parser.add_argument("--window", type=int, default=250, help="length of the moving RMS window, in steps")
    parser.add_argument("--domain", choices=["fluid", "solid", "all"],
                        help="part of the mesh for d, v and p (default: solid for d, fluid for v and p)")
    parser.add_argument("--stress-strain", type=Path,
                        help=f"output of vaspx-compute-stress, for strain and stress (default "
                             f"<output>/{STRESS_STRAIN_NAME})")
    parser.add_argument("--verbose", action="store_true", help="print timings")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_arguments(argv)
    paths = resolve_run_paths(args)
    tic = time.perf_counter()
    written = create_hi_pass_visualization(
        paths.inputs, paths.parameters, paths.output, quantity=args.quantity,
        bands=parse_bands(args.bands, args.band_types), multiband=args.multiband, order=args.order,
        amplitude=args.amplitude, window=args.window, domain=args.domain, stress_strain=args.stress_strain,
        start=args.start_time, end=args.end_time, stride=args.stride, verbose=args.verbose)
    if MPI.COMM_WORLD.rank == 0:
        print(f"Wrote {', '.join(str(p) for p in written)} in {time.perf_counter() - tic:.1f} s")


if __name__ == "__main__":
    main()
