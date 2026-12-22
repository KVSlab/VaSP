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
    """The mesh and tags of the first of ``inputs``, and the point data of every step read onto that mesh.

    The steps are those at which every one of the point or cell data ``names`` was written or, without ``names``,
    those that hold data (see :py:func:`vasp.postprocessing.vtkhdf.time_series`); reading a field at a step it was
    not written at raises. Point data lives at the geometry nodes, so a field is read into the space of
    :py:func:`scifem.mesh.create_geometry_function_space`, whose dof ``i`` is geometry node ``i``.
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
