# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Stress and strain in the solid of an FSI run (``vaspx-compute-stress``).

At each selected step, from the displacement ``d`` with ``F = I + grad d``, on the solid cells:

- ``TrueStress``: Cauchy stress ``J^-1 F S F^T``, with ``S`` from the material of each solid cell tag
- ``GreenLagrangeStrain``: ``E = (F^T F - I) / 2``
- ``MaxPrincipalStress``, ``MaxPrincipalStrain``: the largest eigenvalue of each

and over the steps the time averages ``MaxPrincipalStress_avg`` and ``MaxPrincipalStrain_avg`` (trapezoidal
rule). Each field is one value per cell (DG0): the value at the cell's midpoint. With the P2 displacement, ``F``
is linear on a cell and the stress and strain are not, so the midpoint value approximates the cell average.

The output is cell data on the solid cells of the run's mesh, with their cell tags as ``domains``. 3D runs only.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Sequence

import dolfinx
import io4dolfinx
import numpy as np
import numpy.typing as npt
import ufl
from mpi4py import MPI

from vasp.postprocessing.fsi_run import add_run_arguments, add_time_arguments, read_parameters, resolve_run_paths
from vasp.postprocessing.postprocessing_fenicsx.fsi_output import FSIOutput
from vasp.postprocessing.postprocessing_fenicsx.materials import (Material, cauchy_stress, check_material,
                                                                  green_lagrange_strain)
from vasp.postprocessing.vtkhdf import Step

OUTPUT_NAME = "stress_strain.vtkhdf"
AVERAGE_NAME = "stress_strain_avg.vtkhdf"


class StressStrain:
    """Stress and strain on the solid submesh of ``run``, in DG0, evaluated with :py:meth:`compute`.

    Args:
        run: The FSI output
        materials: The ``solid_materials`` of the run; each one's ``cell_tag`` marks its cells
    """

    def __init__(self, run: FSIOutput, materials: Sequence[Material]):
        for m in materials:
            check_material(m)
        self._run = run
        mesh = run.mesh
        tdim = mesh.topology.dim
        # The same on every rank, so all raise together. A 2D run is read back with 3D points (VTKHDF stores
        # three coordinates), so the cells tell it apart, not the geometry alone.
        if tdim != 3 or mesh.geometry.dim != 3:
            raise ValueError(f"Stress and strain are computed for 3D runs only; this run's mesh has {tdim}D cells "
                             f"in {mesh.geometry.dim}D")
        num_owned = mesh.topology.index_map(tdim).size_local
        tag_of_cell = np.full(num_owned + mesh.topology.index_map(tdim).num_ghosts, -1, dtype=np.int64)
        tag_of_cell[run.cell_tags.indices] = run.cell_tags.values
        tags = [int(m["cell_tag"]) for m in materials]
        solid = np.flatnonzero(np.isin(tag_of_cell[:num_owned], tags)).astype(np.int32)
        self.mesh, entity_map, _, self._nodes = dolfinx.mesh.create_submesh(mesh, tdim, solid)
        num_cells = self.mesh.topology.index_map(tdim).size_local
        parent = entity_map.sub_topology_to_topology(np.arange(num_cells, dtype=np.int32), inverse=False)
        self.cell_tags = tag_of_cell[parent]

        self.d = dolfinx.fem.Function(run.function_space(3, self.mesh), name="displacement")
        dtype = self.mesh.geometry.x.dtype
        T = dolfinx.fem.functionspace(self.mesh, ("DG", 0, (3, 3)))
        Q = dolfinx.fem.functionspace(self.mesh, ("DG", 0))
        assert np.array_equal(T.dofmap.list, Q.dofmap.list)
        self.stress = dolfinx.fem.Function(T, name="TrueStress")
        self.strain = dolfinx.fem.Function(T, name="GreenLagrangeStrain")
        self.max_principal_stress = dolfinx.fem.Function(Q, name="MaxPrincipalStress")
        self.max_principal_strain = dolfinx.fem.Function(Q, name="MaxPrincipalStrain")

        # One compiled expression per material, evaluated on its cells at every step
        F = ufl.Identity(3) + ufl.grad(self.d)
        points = T.element.interpolation_points
        self._expressions = []
        for m in materials:
            cells = np.flatnonzero(self.cell_tags == int(m["cell_tag"])).astype(np.int32)
            if mesh.comm.allreduce(len(cells)) == 0:
                raise ValueError(f"No cells have the cell tag {m['cell_tag']} of material {m['model']}")
            stress = dolfinx.fem.Expression(cauchy_stress(F, m), points, dtype=dtype)
            self._expressions.append((cells, stress))
        self._strain = dolfinx.fem.Expression(green_lagrange_strain(F), points, dtype=dtype)

    def compute(self, step: Step) -> None:
        """Read the displacement at ``step`` and update the fields."""
        self._run.read("displacement", step, self.d, self._nodes)
        for cells, stress in self._expressions:
            self.stress.interpolate(stress, cells0=cells)
        self.strain.interpolate(self._strain)
        for tensor, principal in ((self.stress, self.max_principal_stress),
                                  (self.strain, self.max_principal_strain)):
            principal.x.array[:] = np.linalg.eigvalsh(tensor.x.array.reshape(-1, 3, 3))[:, -1]


class TimeAverage:
    """Trapezoidal time average of a sequence of arrays; with one sample, that sample."""

    def __init__(self) -> None:
        self._integral: npt.NDArray[np.floating] | None = None
        self._prev: npt.NDArray[np.floating] | None = None
        self._t_first = self._t_prev = 0.0

    def add(self, values: npt.NDArray[np.floating], t: float) -> None:
        if self._prev is None:
            self._integral = np.zeros_like(values)
            self._t_first = t
        else:
            assert self._integral is not None and t > self._t_prev, "Samples must be added in increasing time"
            self._integral += 0.5 * (t - self._t_prev) * (self._prev + values)
        self._prev = values.copy()
        self._t_prev = t

    def compute(self) -> npt.NDArray[np.floating]:
        assert self._prev is not None and self._integral is not None, "No samples added"
        if self._t_prev == self._t_first:
            return self._prev.copy()
        return self._integral / (self._t_prev - self._t_first)


def compute_stress_strain(inputs: Sequence[Path], parameters: Path, output: Path, start: float | None = None,
                          end: float | None = None, stride: int = 1, comm: MPI.Comm = MPI.COMM_WORLD,
                          verbose: bool = True) -> list[Path]:
    """Write the stress and strain of a run to ``output``; returns the paths written."""
    def log(*args):
        if verbose and comm.rank == 0:
            print(*args, flush=True)

    prm = read_parameters(parameters)
    materials = prm.solid_materials
    if not materials:
        raise ValueError(f"{parameters} has no solid_materials")
    t0 = time.perf_counter()
    run = FSIOutput(inputs, comm)
    present = set().union(*comm.allgather(set(np.unique(run.cell_tags.values).tolist())))
    unknown = present - {prm.fluid_tag} - {int(m["cell_tag"]) for m in materials}
    if unknown:
        raise ValueError(f"Cell tags {sorted(unknown)} are neither fluid nor in solid_materials")
    steps = run.select_steps(start, end, stride)
    if not steps:
        raise ValueError(f"No steps in [{start}, {end}]")
    fields = StressStrain(run, materials)
    # The cell tags as cell data, which ParaView can threshold
    cell_tags = dolfinx.fem.Function(fields.max_principal_stress.function_space, name="domains")
    cell_tags.x.array[:] = fields.cell_tags

    def write(path: Path, u: dolfinx.fem.Function, t: float) -> None:
        io4dolfinx.write_cell_data(path, u, time=t, mode=io4dolfinx.FileMode.append, backend_args=None,
                                   backend="vtkhdf")

    def write_mesh(path: Path, t: float) -> None:
        io4dolfinx.write_mesh(path, fields.mesh, time=t, backend="vtkhdf")
        write(path, cell_tags, t)  # holds for all later steps

    if comm.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    path, average_path = output / OUTPUT_NAME, output / AVERAGE_NAME
    write_mesh(path, steps[0].time)
    log(f"Set up in {time.perf_counter() - t0:.2f} s; {len(steps)} steps from t = {steps[0].time:g} "
        f"to {steps[-1].time:g}")

    averages = {f.name: TimeAverage() for f in (fields.max_principal_stress, fields.max_principal_strain)}
    for k, step in enumerate(steps):
        t1 = time.perf_counter()
        fields.compute(step)
        for f in (fields.stress, fields.strain, fields.max_principal_stress, fields.max_principal_strain):
            write(path, f, step.time)
        for f in (fields.max_principal_stress, fields.max_principal_strain):
            averages[f.name].add(f.x.array, step.time)
        log(f"Step {k + 1}/{len(steps)}, t = {step.time:g}: {time.perf_counter() - t1:.2f} s")

    # The averages are stamped with the time of the last step, as those of vaspx-compute-hemo
    write_mesh(average_path, steps[-1].time)
    for name, average in averages.items():
        u = dolfinx.fem.Function(fields.max_principal_stress.function_space, name=f"{name}_avg")
        u.x.array[:] = average.compute()
        write(average_path, u, steps[-1].time)
    run.close()
    log(f"Wrote {path} and {average_path} in {time.perf_counter() - t0:.2f} s")
    return [path, average_path]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_run_arguments(parser)
    add_time_arguments(parser)
    args = parser.parse_args(argv)
    paths = resolve_run_paths(args)
    compute_stress_strain(paths.inputs, paths.parameters, paths.output, args.start_time, args.end_time,
                          args.stride)


if __name__ == "__main__":
    main()
