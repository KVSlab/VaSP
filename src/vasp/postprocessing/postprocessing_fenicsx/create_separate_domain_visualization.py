# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Write the fluid and solid fields of an FSI run on the fluid and solid submeshes, as VTKHDF files for ParaView.

The legacy chain needed ``vasp-refine-mesh``, ``vasp-separate-mesh`` and ``vasp-create-hdf5`` first. Here the
submeshes are cut from the run's degree-2 mesh with ``dolfinx.mesh.create_submesh`` and the values copied from
its nodes, so no intermediate files are written.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import dolfinx
import io4dolfinx
import numpy as np
from mpi4py import MPI

from vasp.postprocessing.fsi_run import add_run_arguments, add_time_arguments, read_parameters, resolve_run_paths
from vasp.postprocessing.postprocessing_fenicsx.fsi_output import FSIOutput

FIELDS = {"displacement": 3, "velocity": 3, "pressure": 1}
DEFAULT_FIELDS: dict[str, Sequence[str]] = {"fluid": ["velocity", "pressure"], "solid": ["displacement"]}


def create_separate_domain_visualization(inputs: Sequence[str | Path], parameters: str | Path,
                                         output: str | Path, fields: dict[str, Sequence[str]] | None = None,
                                         start: float | None = None, end: float | None = None, stride: int = 1,
                                         backend_args: dict[str, Any] | None = None,
                                         comm: MPI.Comm = MPI.COMM_WORLD, verbose: bool = False) -> dict[str, Path]:
    """Write ``<output>/fluid.vtkhdf`` and ``<output>/solid.vtkhdf``: the submesh of the fluid cell tag and of
    all solid cell tags, with ``fields[domain]`` at the selected steps. A submesh of several cell tags (solid
    materials) also gets them, as cell tags ``domains``. ``backend_args`` go to io4dolfinx. Returns the path of
    each domain's file.
    """
    tic = time.perf_counter()
    selected = DEFAULT_FIELDS if fields is None else fields
    unknown = {f for names in selected.values() for f in names} - FIELDS.keys()
    if unknown:
        raise ValueError(f"Unknown fields {sorted(unknown)}; choose from {list(FIELDS)}")
    prm = read_parameters(parameters)
    output = Path(output)
    if comm.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    comm.barrier()

    run = FSIOutput(inputs, comm)
    steps = run.select_steps(start, end, stride)
    if not steps:
        raise ValueError(f"No steps in [{start}, {end}]")
    mesh, tdim = run.mesh, run.mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    tag_of_cell = np.zeros(num_cells, dtype=run.cell_tags.values.dtype)
    tag_of_cell[run.cell_tags.indices] = run.cell_tags.values

    tags = {"fluid": [prm.fluid_tag], "solid": prm.solid_tags}
    # The cells of each domain; checked for all domains before any file is written
    cells_of = {domain: np.flatnonzero(np.isin(tag_of_cell, tags[domain])).astype(np.int32)
                for domain, names in selected.items() if names}
    for domain, cells in cells_of.items():
        if comm.allreduce(len(cells)) == 0:
            raise ValueError(f"No cells have the {domain} cell tags {tags[domain]}")
    domains = []  # (path, node map, {field: submesh function})
    for domain, cells in cells_of.items():
        names = selected[domain]
        submesh, cell_map, _, nodes = dolfinx.mesh.create_submesh(mesh, tdim, cells)
        path = output / f"{domain}.vtkhdf"
        io4dolfinx.write_mesh(path, submesh, time=steps[0].time, backend="vtkhdf", backend_args=backend_args)
        if len(tags[domain]) > 1:
            num_sub = submesh.topology.index_map(tdim).size_local + submesh.topology.index_map(tdim).num_ghosts
            sub_cells = np.arange(num_sub, dtype=np.int32)
            parent_cells = cell_map.sub_topology_to_topology(sub_cells, inverse=False)
            sub_tags = dolfinx.mesh.meshtags(submesh, tdim, sub_cells, tag_of_cell[parent_cells])
            io4dolfinx.write_meshtags(path, submesh, sub_tags, meshtag_name="domains", backend="vtkhdf",
                                      backend_args=backend_args)
        functions = {name: dolfinx.fem.Function(run.function_space(FIELDS[name], submesh), name=name)
                     for name in names}
        domains.append((path, nodes, functions))

    # Each field is read once per step onto the whole mesh, then copied to the submeshes
    needed = sorted({name for _, _, functions in domains for name in functions})
    parent = {name: dolfinx.fem.Function(run.function_space(FIELDS[name])) for name in needed}
    if verbose and comm.rank == 0:
        print(f"Set up in {time.perf_counter() - tic:.2f} s", flush=True)
    for step in steps:
        tic = time.perf_counter()
        for name, u in parent.items():
            run.read(name, step, u)
        for path, nodes, functions in domains:
            for name, u in functions.items():
                bs = FIELDS[name]
                u.x.array[:] = parent[name].x.array.reshape(-1, bs)[nodes].ravel()
                io4dolfinx.write_point_data(path, u, time=step.time, mode=io4dolfinx.FileMode.append,
                                            backend_args=backend_args, backend="vtkhdf")
        if verbose and comm.rank == 0:
            print(f"t = {step.time:.6g}: {time.perf_counter() - tic:.2f} s", flush=True)
    run.close()
    return {domain: output / f"{domain}.vtkhdf" for domain, names in selected.items() if names}


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_run_arguments(parser)
    parser.add_argument("--fluid-fields", nargs="*", choices=list(FIELDS), default=DEFAULT_FIELDS["fluid"],
                        help="fields to write on the fluid submesh; add displacement to warp the fluid in ParaView")
    parser.add_argument("--solid-fields", nargs="*", choices=list(FIELDS), default=DEFAULT_FIELDS["solid"],
                        help="fields to write on the solid submesh")
    add_time_arguments(parser)
    parser.add_argument("--verbose", action="store_true", help="print the time of each step")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_arguments(argv)
    paths = resolve_run_paths(args)
    tic = time.perf_counter()
    written = create_separate_domain_visualization(
        paths.inputs, paths.parameters, paths.output,
        fields={"fluid": args.fluid_fields, "solid": args.solid_fields},
        start=args.start_time, end=args.end_time, stride=args.stride, verbose=args.verbose)
    if MPI.COMM_WORLD.rank == 0:
        print(f"Wrote {', '.join(str(p) for p in written.values())} in {time.perf_counter() - tic:.1f} s")


if __name__ == "__main__":
    main()
