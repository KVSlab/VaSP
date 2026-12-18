# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Filter a field of an FSI run in time at every node, to show where in the geometry the content of a frequency
band (flow instability, wall vibration) is (``vaspx-create-hi-pass-viz``).

Each node's time series is filtered on its own with a zero-phase Butterworth filter, so the work splits over the
ranks by node: each rank reads its nodes at every selected step, filters them and writes the result. With
``--amplitude``, the moving root-mean-square of the filtered field is written too, with its magnitude (vectors)
or largest eigenvalue (tensors), and the percentiles of that over the nodes at each step go to a CSV file.
With ``--points``, the raw and filtered time series at the nodes nearest the given points go to CSV files too.

The fields are read from the run (``d``, ``v``, ``p``, at the nodes) or from the output of
``vaspx-compute-stress`` (``strain``, ``stress``, one value per cell: there "node" below means cell). Filter
transients and the cut-short RMS window make the first and last steps less reliable: select a window with some
margin around the time of interest.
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
from scipy.spatial import cKDTree

from vasp.postprocessing.fsi_run import add_run_arguments, add_time_arguments, read_parameters, resolve_run_paths
from vasp.postprocessing.postprocessing_fenicsx.compute_stress_strain import OUTPUT_NAME as STRESS_STRAIN_NAME
from vasp.postprocessing.postprocessing_fenicsx.fsi_output import FSIOutput
from vasp.postprocessing.temporal_filter import (Band, design_filter, filter_series, moving_rms, parse_bands,
                                                 sampling_frequency)

OUTPUT_FOLDER = "hi_pass"
# The columns of the amplitude CSV after the time, as the legacy tool wrote them (the composite spectrogram of the
# legacy tools plots column 10, the 99th percentile), then the input row and position of the node of largest
# amplitude
PERCENTILES = [95, 5, 100, 0, 50, 90, 10, 97.5, 2.5, 99, 1]
AMPLITUDE_HEADER = ("time (s), 95th percentile amplitude, 5th percentile amplitude, maximum amplitude, "
                    "minimum amplitude, average amplitude, 90th percentile amplitude, 10th percentile amplitude, "
                    "97.5th percentile amplitude, 2.5th percentile amplitude, 99th percentile amplitude, "
                    "1st percentile amplitude, ID of node with max amplitude, x of node with max amplitude, "
                    "y of node with max amplitude, z of node with max amplitude")
COMPONENTS = {1: [""], 3: ["_x", "_y", "_z"], 9: [f"_{a}{b}" for a in "xyz" for b in "xyz"]}


@dataclass(frozen=True)
class Quantity:
    field: str
    value_size: int
    domain: str | None  # default domain of a run field; None for the stress-strain output
    principal: str = ""  # name of the largest eigenvalue, for tensors


# Default length of the moving RMS window, in steps, as in the legacy tool
WINDOW = 250
TENSOR_WINDOW = 50  # strain and stress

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


def _dof_input_rows(space: dolfinx.fem.FunctionSpace, nodes: npt.NDArray[np.int32] | None,
                    parent: dolfinx.mesh.Mesh) -> npt.NDArray[np.int64]:
    """The row in the input file of each owned dof (block) of a geometry space of ``parent`` or a submesh of it
    with parent nodes ``nodes`` (the point), or of DG0 on ``parent`` (the cell)."""
    num_owned = space.dofmap.index_map.size_local
    if space.ufl_element().embedded_superdegree > 0:
        rows = np.asarray(parent.geometry.input_global_indices, dtype=np.int64)
        return (rows if nodes is None else rows[nodes])[:num_owned]
    cells = np.arange(num_owned, dtype=np.int32)
    rows = np.empty(num_owned, dtype=np.int64)
    rows[space.dofmap.list[cells, 0]] = np.asarray(space.mesh.topology.original_cell_index)[cells]
    return rows


def _dof_positions(space: dolfinx.fem.FunctionSpace) -> npt.NDArray[np.floating]:
    """The position of each owned dof (block) of a geometry space (its node) or of DG0 (its cell midpoint)."""
    num_owned = space.dofmap.index_map.size_local
    if space.ufl_element().embedded_superdegree > 0:
        return space.mesh.geometry.x[:num_owned]  # the dofs of a geometry space are the mesh nodes
    cells = np.arange(num_owned, dtype=np.int32)
    x = np.empty((num_owned, 3))
    x[space.dofmap.list[cells, 0]] = dolfinx.mesh.compute_midpoints(space.mesh, space.mesh.topology.dim, cells)
    return x


class PointTraces:
    """The time series at the owned node nearest each of ``points``, over all ranks."""

    def __init__(self, space: dolfinx.fem.FunctionSpace, points: npt.ArrayLike, comm: MPI.Comm):
        self.comm, self.points = comm, np.reshape(np.asarray(points, dtype=np.float64), (-1, 3))
        x = _dof_positions(space)
        if len(x):
            distance, self.local = cKDTree(x).query(self.points)
        else:
            distance, self.local = np.full(len(self.points), np.inf), np.zeros(len(self.points), dtype=np.int64)
        # The lowest rank wins a tie
        self.owner = np.argmin(comm.allgather(distance), axis=0)
        self.mine = np.flatnonzero(self.owner == comm.rank)
        self.nodes = self._gather({int(i): np.append(x[self.local[i]], distance[i]) for i in self.mine})

    def _gather(self, mine: dict[int, npt.NDArray[np.floating]]) -> npt.NDArray[np.floating] | None:
        """On rank 0, the arrays of every point stacked on the last axis; on other ranks None."""
        gathered = self.comm.gather(mine, root=0)
        if gathered is None:
            return None
        merged = {i: v for part in gathered for i, v in part.items()}
        return np.stack([merged[i] for i in range(len(self.points))], axis=-1)

    def gather(self, values: npt.NDArray[np.floating], size: int) -> npt.NDArray[np.floating] | None:
        """On rank 0, the series (steps, size, points) at the points of ``values`` (steps, local nodes * size)."""
        return self._gather({int(i): values[:, self.local[i] * size:(self.local[i] + 1) * size] for i in self.mine})

    def write_nodes(self, path: Path) -> None:
        if self.nodes is not None:
            table = np.column_stack([np.arange(len(self.points)), self.points, self.nodes.T])
            np.savetxt(path, table, delimiter=",", header="point,x,y,z,node_x,node_y,node_z,distance",
                       comments="", fmt=["%d"] + ["%.17g"] * 7)


def _trace_columns(field: str, suffix: str, values: npt.NDArray[np.floating]) -> list[tuple[str, npt.NDArray]]:
    """Named columns (steps, points) of a series (steps, size, points), with the magnitude of a vector."""
    columns = [(f"{field}{c}{suffix}", values[:, k]) for k, c in enumerate(COMPONENTS[values.shape[1]])]
    if values.shape[1] == 3:
        columns.append((f"{field}_magnitude{suffix}", np.linalg.norm(values, axis=1)))
    return columns


def _write_traces(folder: Path, stem: str, times: npt.NDArray[np.float64],
                  columns: list[tuple[str, npt.NDArray]]) -> None:
    """``<stem>_point_<i>.csv``: the time and ``columns`` (steps, points) at point i."""
    header = ",".join(["time"] + [name for name, _ in columns])
    for i in range(columns[0][1].shape[1]):
        table = np.column_stack([times] + [values[:, i] for _, values in columns])
        np.savetxt(folder / f"{stem}_point_{i}.csv", table, delimiter=",", header=header, comments="")


def create_hi_pass_visualization(inputs: Sequence[str | Path], parameters: str | Path, output: str | Path,
                                 quantity: str = "v", bands: Sequence[Band] = (Band(25, 1000),),
                                 multiband: bool = False, order: int = 5, amplitude: bool = False,
                                 window: int | None = None, domain: str | None = None,
                                 stress_strain: str | Path | None = None, points: npt.ArrayLike | None = None,
                                 start: float | None = None,
                                 end: float | None = None, stride: int = 1,
                                 backend_args: dict[str, Any] | None = None, comm: MPI.Comm = MPI.COMM_WORLD,
                                 verbose: bool = False) -> list[Path]:
    """Write ``<output>/hi_pass/<field>_<band>.vtkhdf`` for each of ``bands``, or one file for all of them
    chained if ``multiband``, with the filtered field at the selected steps. With ``amplitude``, the file also
    holds its moving RMS over ``window`` steps (default 250, and 50 for strain and stress, as in the legacy tool;
    it must be shorter than the selected steps) and the magnitude of that, whose percentiles over the nodes at
    each step go to ``<field>_<band>_amplitude.csv``, in the columns of the legacy tool (see
    ``AMPLITUDE_HEADER``): the time, the percentiles, and the row in the input file of the node (cell) of largest
    amplitude, followed by its position. ``domain`` (fluid, solid or all) is the part of the mesh of ``d``, ``v``
    and ``p`` (default: solid for d, fluid for v and p; refused for strain and stress). ``strain`` and ``stress``
    are read from ``stress_strain`` (default ``<output>/stress_strain.vtkhdf``). ``points`` (x y z of each, flat
    or (n, 3)) adds ``<field>_points.csv`` with the node of the domain nearest each point, and
    ``<field>_<band>_point_<i>.csv`` with the raw and filtered series there (and the amplitude). Returns the paths
    of the VTKHDF files.
    """
    def log(message: str) -> None:
        if verbose and comm.rank == 0:
            print(message, flush=True)

    tic = time.perf_counter()
    if quantity not in QUANTITIES:
        raise ValueError(f"Unknown quantity '{quantity}'; choose from {list(QUANTITIES)}")
    q = QUANTITIES[quantity]
    output = Path(output)
    if points is not None and (np.size(points) == 0 or np.size(points) % 3):
        raise ValueError("points needs x y z of each point")
    if q.domain is None:
        if domain is not None:
            raise ValueError(f"--domain does not apply to {quantity}: it is read on the cells of the output of "
                             "vaspx-compute-stress")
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
    cell_data = q.domain is None
    steps = run.select_steps(start, end, stride)
    times = np.array([s.time for s in steps])
    fs = sampling_frequency(times)
    if window is None:
        window = TENSOR_WINDOW if q.domain is None else WINDOW
    if amplitude and window >= len(steps):
        # Every rank selects the same steps, so every rank raises
        run.close()
        raise ValueError(f"The RMS window of {window} steps is not shorter than the {len(steps)} selected steps: the "
                         "moving RMS would be close to the RMS of the whole series at every step. Give a shorter "
                         "--window, or select more steps")
    groups = [list(bands)] if multiband else [[b] for b in bands]
    filters = [design_filter(group, fs, order) for group in groups]  # check the bands before reading

    def function_space(size: int) -> dolfinx.fem.FunctionSpace:
        if cell_data:
            return dolfinx.fem.functionspace(mesh, ("DG", 0, (size,)) if size > 1 else ("DG", 0))
        return run.function_space(size, mesh)

    space = function_space(q.value_size)
    u = dolfinx.fem.Function(space, name=q.field)
    data = np.empty((len(steps), len(u.x.array)))
    for k, step in enumerate(steps):
        if cell_data:
            run.read_cells(q.field, step, u)
        else:
            run.read(q.field, step, u, nodes)
        data[k] = u.x.array
    run.close()
    log(f"Read {len(steps)} steps from t = {times[0]:g} to {times[-1]:g} ({fs:g} Hz) in "
        f"{time.perf_counter() - tic:.2f} s; {comm.allreduce(data.nbytes) / 2**30:.2f} GiB on all ranks")

    folder = output / OUTPUT_FOLDER
    if comm.rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    traces = raw = None
    if points is not None:
        traces = PointTraces(space, points, comm)
        traces.write_nodes(folder / f"{q.field}_points.csv")
        raw = traces.gather(data, q.value_size)  # before the last filter overwrites it
    num_owned = space.dofmap.index_map.size_local
    # The input row and position of every node, on rank 0, to say where the amplitude is largest
    where = np.empty((0, 4))
    if amplitude:
        gathered = comm.gather(np.column_stack([_dof_input_rows(space, nodes, run.mesh), _dof_positions(space)]),
                               root=0)
        where = np.concatenate(gathered) if gathered is not None else where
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
            functions.append((dolfinx.fem.Function(function_space(1), name=name), magnitude))
        log(f"{stem}: filtered in {time.perf_counter() - tic:.2f} s")

        tic = time.perf_counter()
        path = folder / f"{stem}.vtkhdf"
        io4dolfinx.write_mesh(path, mesh, time=times[0], backend="vtkhdf", backend_args=backend_args)
        for k, t in enumerate(times):
            for f, values in functions:
                f.x.array[:] = values[k]
                write = io4dolfinx.write_cell_data if cell_data else io4dolfinx.write_point_data
                write(path, f, time=t, mode=io4dolfinx.FileMode.append, backend_args=backend_args,
                      backend="vtkhdf")
            if amplitude:
                owned = comm.gather(magnitude[k, :num_owned], root=0)
                if owned is not None:  # rank 0
                    values = np.concatenate(owned)
                    csv_rows.append([t, *np.percentile(values, PERCENTILES), *where[np.argmax(values)]])
        if amplitude and comm.rank == 0:
            np.savetxt(folder / f"{stem}_amplitude.csv", np.array(csv_rows), delimiter=",", header=AMPLITUDE_HEADER)
        if traces is not None:
            filtered_traces = traces.gather(filtered, q.value_size)
            amplitude_traces = traces.gather(magnitude, 1) if amplitude else None
            if raw is not None and filtered_traces is not None:  # rank 0
                columns = _trace_columns(q.field, "", raw) + _trace_columns(q.field, "_filtered", filtered_traces)
                if amplitude_traces is not None:
                    columns.append((name, amplitude_traces[:, 0]))
                _write_traces(folder, stem, times, columns)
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
    parser.add_argument("--window", type=int,
                        help=f"length of the moving RMS window, in steps, shorter than the selected steps (default "
                             f"{WINDOW}, {TENSOR_WINDOW} for strain and stress, as in the legacy tool)")
    parser.add_argument("--domain", choices=["fluid", "solid", "all"],
                        help="part of the mesh for d, v and p (default: solid for d, fluid for v and p); not for "
                             "strain and stress")
    parser.add_argument("--stress-strain", type=Path,
                        help=f"output of vaspx-compute-stress, for strain and stress (default "
                             f"<output>/{STRESS_STRAIN_NAME})")
    parser.add_argument("--points", type=float, nargs="+",
                        help="x y z of each point: write the raw and filtered series at the nearest node to CSV")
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
        points=args.points,
        start=args.start_time, end=args.end_time, stride=args.stride, verbose=args.verbose)
    if MPI.COMM_WORLD.rank == 0:
        print(f"Wrote {', '.join(str(p) for p in written)} in {time.perf_counter() - tic:.1f} s")


if __name__ == "__main__":
    main()
