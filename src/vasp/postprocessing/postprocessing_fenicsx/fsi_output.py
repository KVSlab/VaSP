# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Read the output of an FSI run (see :py:mod:`vasp.postprocessing.fsi_run`) into dolfinx."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Sequence

import dolfinx
import io4dolfinx
import numpy as np
import numpy.typing as npt
import scifem.mesh
from mpi4py import MPI

from vasp.postprocessing.vtkhdf import Step, VTKHDFFile, match_points, select_steps, time_series


class FSIOutput:
    """The mesh and tags of the first of ``inputs``, and the point and cell data of every step read onto that
    mesh.

    Point data lives at the geometry nodes, so a field is read into the space of
    :py:func:`scifem.mesh.create_geometry_function_space`, whose dof ``i`` is geometry node ``i``. Cell data is
    read into DG0.
    """

    def __init__(self, inputs: Sequence[str | Path], comm: MPI.Comm = MPI.COMM_WORLD):
        self.files = [VTKHDFFile(p) for p in inputs]
        self.steps = time_series(self.files)
        first = self.files[0]
        self.mesh = io4dolfinx.read_mesh(first.path, comm, backend="vtkhdf", time=first.times[0])
        # Row of each local geometry node in each file
        self._rows = [np.asarray(self.mesh.geometry.input_global_indices, dtype=np.int64)]
        for f in self.files[1:]:
            self._rows.append(match_points(self.mesh.geometry.x, f.points()))
        self._cell_rows: dict[int, npt.NDArray[np.int64]] = {}

    # Read on first use, so that files without tags (the output of other tools) can be read too. Collective:
    # first use must be on every rank
    @cached_property
    def cell_tags(self) -> dolfinx.mesh.MeshTags:
        return io4dolfinx.read_meshtags(self.files[0].path, self.mesh, "domains", backend="vtkhdf")

    @cached_property
    def facet_tags(self) -> dolfinx.mesh.MeshTags:
        return io4dolfinx.read_meshtags(self.files[0].path, self.mesh, "boundaries", backend="vtkhdf")

    def close(self) -> None:
        for f in self.files:
            f.close()

    def select_steps(self, start: float | None = None, end: float | None = None, stride: int = 1) -> list[Step]:
        """Every ``stride``-th step with ``start <= t <= end``."""
        return select_steps(self.steps, start, end, stride)

    def function_space(self, value_size: int, mesh: dolfinx.mesh.Mesh | None = None) -> dolfinx.fem.FunctionSpace:
        """The space of point data with ``value_size`` components, on the run's mesh or a submesh of it."""
        return scifem.mesh.create_geometry_function_space(mesh or self.mesh, value_size)

    def read(self, name: str, step: Step, u: dolfinx.fem.Function,
             nodes: npt.NDArray[np.int32] | None = None) -> None:
        """Read point data ``name`` at ``step`` into ``u``, a function in :py:meth:`function_space`. For a
        submesh, ``nodes`` are the parent geometry nodes of its nodes (the last output of
        :py:func:`dolfinx.mesh.create_submesh`)."""
        rows = self._rows[step.file] if nodes is None else self._rows[step.file][nodes]
        u.x.array[:] = self.files[step.file].read_point_data(name, step.index, rows).ravel()

    def read_cells(self, name: str, step: Step, u: dolfinx.fem.Function) -> None:
        """Read cell data ``name`` at ``step`` into ``u``, a DG0 function on the run's mesh."""
        if step.file not in self._cell_rows:
            # Cells are matched by the mean of their nodes, which the file and the mesh share
            f, tdim = self.files[step.file], self.mesh.topology.dim
            offsets, connectivity, _ = f.cells()
            file_means = (np.add.reduceat(f.points()[connectivity], offsets[:-1] - offsets[0], axis=0)
                          / np.diff(offsets)[:, None])
            num_cells = self.mesh.topology.index_map(tdim).size_local + self.mesh.topology.index_map(tdim).num_ghosts
            means = self.mesh.geometry.x[self.mesh.geometry.dofmap[:num_cells]].mean(axis=1)
            self._cell_rows[step.file] = match_points(means, file_means)
        dofs = u.function_space.dofmap.list[:len(self._cell_rows[step.file]), 0]
        bs = u.function_space.dofmap.bs
        values = self.files[step.file].read_cell_data(name, step.index, self._cell_rows[step.file])
        u.x.array.reshape(-1, bs)[dofs] = values.reshape(len(dofs), bs)
