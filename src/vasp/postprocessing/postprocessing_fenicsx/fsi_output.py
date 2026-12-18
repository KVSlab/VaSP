# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Read the output of an FSI run (see :py:mod:`vasp.postprocessing.fsi_run`) into dolfinx."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Callable, Sequence

import dolfinx
import io4dolfinx
import numpy as np
import numpy.typing as npt
import scifem.mesh
from mpi4py import MPI
from scipy.spatial import cKDTree

from vasp.postprocessing.vtkhdf import PointMatcher, Step, VTKHDFFile, select_steps, time_series

# Points read at a time when matching a file's points: 24 MB of coordinates
MATCH_CHUNK_SIZE = 1 << 20


def match_points_collective(comm: MPI.Comm, reference: npt.NDArray[np.floating], num_points: int,
                            read: Callable[[int, int], npt.NDArray[np.floating]], rtol: float = 1e-8,
                            chunk_size: int = MATCH_CHUNK_SIZE) -> npt.NDArray[np.int64]:
    """The index among ``num_points`` points of each of this rank's ``reference`` points (shape (points, gdim)), as
    :py:func:`vasp.postprocessing.vtkhdf.match_points`, with the points read in chunks by ``read(start, stop)``:
    the points of a file, or e.g. its cell midpoints. The tolerance is ``rtol`` times the size of the bounding box
    of all ranks' reference points.

    Collective. Each rank holds a search tree over its own reference points and one chunk of the points at a
    time, not all the points. Raises on every rank if a point on any rank has no match.
    """
    box = np.concatenate([-reference.min(axis=0, initial=np.inf), reference.max(axis=0, initial=-np.inf)])
    comm.Allreduce(MPI.IN_PLACE, box, op=MPI.MAX)
    gdim = reference.shape[1]
    tol = rtol * float(np.linalg.norm(box[gdim:] + box[:gdim]))
    matcher = PointMatcher(reference, tol)
    for start in range(0, num_points, chunk_size):
        matcher.add(start, read(start, min(start + chunk_size, num_points)))
    num_unmatched = comm.allreduce(matcher.num_unmatched, op=MPI.SUM)
    if num_unmatched:
        raise ValueError(f"{num_unmatched} points have no match within {tol:.3g}: are the files from the same mesh?")
    return matcher.index


class FSIOutput:
    """The mesh and tags of the first of ``inputs``, and the point and cell data of every step read onto that
    mesh.

    The steps are those at which every one of the point or cell data ``names`` was written or, without ``names``,
    those that hold data (see :py:func:`vasp.postprocessing.vtkhdf.time_series`); reading a field at a step it was
    not written at raises. Point data lives at the geometry nodes, so a field is read into the space of
    :py:func:`scifem.mesh.create_geometry_function_space`, whose dof ``i`` is geometry node ``i``. Cell data is
    read into DG0.
    """

    def __init__(self, inputs: Sequence[str | Path], comm: MPI.Comm = MPI.COMM_WORLD,
                 names: Sequence[str] | None = None):
        self.files = [VTKHDFFile(p) for p in inputs]
        self.steps = time_series(self.files, names)
        first = self.files[0]
        self.mesh = io4dolfinx.read_mesh(first.path, comm, backend="vtkhdf", time=first.times[0])
        # Row of each local geometry node in each file
        self._rows = [np.asarray(self.mesh.geometry.input_global_indices, dtype=np.int64)]
        for f in self.files[1:]:
            self._rows.append(match_points_collective(comm, self.mesh.geometry.x, f.num_points(),
                                                      lambda start, stop: f.points(start=start, stop=stop)))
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
        :py:func:`dolfinx.mesh.create_submesh`). Raises if ``name`` was not written at ``step``."""
        rows = self._rows[step.file] if nodes is None else self._rows[step.file][nodes]
        u.x.array[:] = self.files[step.file].read_point_data(name, step.index, rows).ravel()

    def read_cells(self, name: str, step: Step, u: dolfinx.fem.Function) -> None:
        """Read cell data ``name`` at ``step`` into ``u``, a DG0 function on the run's mesh. Collective on the
        first read of each file, which raises on every rank if a cell of the mesh is not in the file."""
        if step.file not in self._cell_rows:
            # Cells are matched by the mean of their nodes, which the file and the mesh share. Each rank reads all
            # the file's points and cells, which limits this to meshes whose cells fit in each rank's memory
            # (about 40 bytes per cell and 24 per point, once per file), but matches them in chunks against a
            # tree of its own cells only
            f, tdim, comm = self.files[step.file], self.mesh.topology.dim, self.mesh.comm
            num_cells = self.mesh.topology.index_map(tdim).size_local + self.mesh.topology.index_map(tdim).num_ghosts
            tree = cKDTree(self.mesh.geometry.x[self.mesh.geometry.dofmap[:num_cells]].mean(axis=1))
            points = f.points()
            offsets, connectivity, _ = f.cells()
            offsets = offsets - offsets[0]
            tol = 1e-8 * np.linalg.norm(points.max(axis=0) - points.min(axis=0))
            rows = np.full(num_cells, -1, dtype=np.int64)
            chunk = 2**18
            for start in range(0, len(offsets) - 1, chunk):
                o = offsets[start:start + chunk + 1]
                means = (np.add.reduceat(points[connectivity[o[0]:o[-1]]], o[:-1] - o[0], axis=0)
                         / np.diff(o)[:, None])
                distance, cell = tree.query(means, distance_upper_bound=tol)
                found = np.isfinite(distance)
                rows[cell[found]] = start + np.flatnonzero(found)
            missing = comm.allreduce(int(np.count_nonzero(rows < 0)))
            if missing:
                raise ValueError(f"{missing} cells have no match within {tol:.3g} in {f.path}: are the files from "
                                 "the same mesh?")
            self._cell_rows[step.file] = rows
        dofs = u.function_space.dofmap.list[:len(self._cell_rows[step.file]), 0]
        bs = u.function_space.dofmap.bs
        values = self.files[step.file].read_cell_data(name, step.index, self._cell_rows[step.file])
        u.x.array.reshape(-1, bs)[dofs] = values.reshape(len(dofs), bs)
