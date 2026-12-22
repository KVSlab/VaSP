# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Read io4dolfinx VTKHDF output with h5py alone, for the tools that don't use dolfinx.

io4dolfinx orders the points of a file by the partition of the run that wrote it, so the same mesh written on
different numbers of ranks has its points in different orders. Points are therefore matched between files by
their coordinates (:py:func:`match_points`), never by index.

A file has one list of step times for all its arrays, but an array need not be written at every step: io4dolfinx
writes the mesh at a time of its own (often t = 0, before any data), and a field may be written at only some of
the steps. VTKHDF needs data at every step, so io4dolfinx points such a step at the data of another write, which
would read as that other time's values. It records the steps at which each array was really written in
``/io4dolfinx/<mesh>/{Point,Cell}Data/<name>/Steps``. The reader takes those steps only, and refuses to read an
array at a step it was not written at. Arrays without that record (written by another program) count as written
at every step, as VTKHDF defines them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

# Read rows one by one (an h5py point selection) instead of the block that spans them below this fill ratio
_SPARSE_READ_RATIO = 1 / 64
# Times closer than this fraction of the smallest time step of a run are the same time. Times accumulated by
# t += dt drift from n * dt by much more than round-off (1.7e-12 after 95,100 steps of 1e-5), but stay far closer
# than a time step
TIME_TOLERANCE = 1e-3


def time_tolerance(*times: npt.ArrayLike) -> float:
    """The tolerance within which two times of a run are the same: :py:data:`TIME_TOLERANCE` times the smallest
    time step within any of the series ``times`` (or a relative 1e-12 if none has two steps)."""
    arrays = [np.sort(np.asarray(t, dtype=np.float64).ravel()) for t in times]
    spacings = np.concatenate([np.diff(t) for t in arrays] + [np.empty(0)])
    spacings = spacings[spacings > 0]
    if len(spacings):
        return TIME_TOLERANCE * float(np.min(spacings))
    return 1e-12 * max((float(np.max(np.abs(t))) for t in arrays if len(t)), default=0.0)


class VTKHDFFile:
    """One VTKHDF file, opened read-only. ``block`` is the unstructured grid to read, ``mesh`` for io4dolfinx."""

    def __init__(self, path: str | Path, block: str = "mesh"):
        self.path = Path(path)
        self._file = h5py.File(self.path, "r")
        root = self._file["VTKHDF"]
        self._block = block
        self._grid = root[block]
        # io4dolfinx writes Steps in each block of a multiblock file and links /VTKHDF/Steps to the first block's;
        # the root's is the fallback for other writers
        self._steps = self._grid["Steps"] if "Steps" in self._grid else root["Steps"]
        self.times: npt.NDArray[np.float64] = self._steps["Values"][:]
        # The reader takes each step to be one piece (part), as io4dolfinx writes it, gathered from all ranks
        parts = self._steps["NumberOfParts"][:] if "NumberOfParts" in self._steps else np.ones(1)
        if np.any(parts != 1):
            self.close()
            raise ValueError(f"{self.path}: block '{block}' has {int(np.max(parts))} parts at a step; only files with "
                             "one part per step, as io4dolfinx writes them, can be read")
        self._written: dict[tuple[str, str], npt.NDArray[np.int64]] = {}

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> VTKHDFFile:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @property
    def point_data_names(self) -> list[str]:
        return list(self._grid["PointData"].keys()) if "PointData" in self._grid else []

    @property
    def cell_data_names(self) -> list[str]:
        return list(self._grid["CellData"].keys()) if "CellData" in self._grid else []

    def _written_steps(self, kind: str, name: str) -> npt.NDArray[np.int64]:
        """Indices into :py:attr:`times` of the steps at which ``kind`` ("Point" or "Cell") data ``name`` was
        written, in increasing order."""
        if (kind, name) not in self._written:
            if name not in self._grid.get(f"{kind}Data", {}):
                raise KeyError(f"{self.path} has no {kind.lower()} data '{name}'")
            record = f"io4dolfinx/{self._block}/{kind}Data/{name}/Steps"
            steps = np.unique(self._file[record][:]) if record in self._file else np.arange(len(self.times))
            self._written[kind, name] = steps.astype(np.int64)
        return self._written[kind, name]

    def point_data_steps(self, name: str) -> npt.NDArray[np.int64]:
        """The steps (indices into :py:attr:`times`) at which point data ``name`` was written."""
        return self._written_steps("Point", name)

    def cell_data_steps(self, name: str) -> npt.NDArray[np.int64]:
        """The steps (indices into :py:attr:`times`) at which cell data ``name`` was written."""
        return self._written_steps("Cell", name)

    def data_steps(self, names: Iterable[str] | None = None) -> npt.NDArray[np.int64]:
        """The steps (indices into :py:attr:`times`) at which every one of the point or cell data ``names`` was
        written. Without ``names``, the steps that hold data: those at which any array was written."""
        def written(name: str) -> npt.NDArray[np.int64]:
            return self.point_data_steps(name) if name in self.point_data_names else self.cell_data_steps(name)

        if names is None:
            steps = [written(name) for name in self.point_data_names + self.cell_data_names]
            return np.unique(np.concatenate(steps)) if steps else np.empty(0, dtype=np.int64)
        result: npt.NDArray[np.int64] = np.arange(len(self.times), dtype=np.int64)
        for name in names:
            result = np.intersect1d(result, written(name)).astype(np.int64)
        return result

    def _check_written(self, kind: str, name: str, step: int) -> None:
        written = self._written_steps(kind, name)
        step = int(np.arange(len(self.times))[step])
        if not np.isin(step, written):
            raise ValueError(f"{self.path} has no {kind.lower()} data '{name}' at step {step} (t = "
                             f"{self.times[step]:.6g}); it was written at t = {self.times[written].tolist()}")

    def _part(self, step: int) -> int:
        """Index of the part of ``step`` in NumberOfPoints, NumberOfCells and NumberOfConnectivityIds."""
        return int(self._steps["PartOffsets"][step]) if "PartOffsets" in self._steps else step

    def num_points(self, step: int = 0) -> int:
        return int(self._grid["NumberOfPoints"][self._part(step)])

    def points(self, step: int = 0, start: int = 0, stop: int | None = None) -> npt.NDArray[np.float64]:
        """The points at ``step``; only those from ``start`` to ``stop`` if given, to read them in chunks."""
        offset = self._steps["PointOffsets"][step]
        stop = self.num_points(step) if stop is None else min(stop, self.num_points(step))
        return self._grid["Points"][offset + start:offset + stop]

    def cells(self, step: int = 0) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.uint8]]:
        """Offsets, connectivity (point indices) and VTK types of the cells at ``step``."""
        cell_offset = self._steps["CellOffsets"][step]
        connectivity_offset = self._steps["ConnectivityIdOffsets"][step]
        num_cells = self._grid["NumberOfCells"][self._part(step)]
        num_ids = self._grid["NumberOfConnectivityIds"][self._part(step)]
        # Offsets has one entry more than there are cells in each part, so its offset adds the parts before
        part_offset = self._steps["PartOffsets"][step] if "PartOffsets" in self._steps else 0
        start = cell_offset + part_offset
        offsets = self._grid["Offsets"][start:start + num_cells + 1]
        connectivity = self._grid["Connectivity"][connectivity_offset:connectivity_offset + num_ids]
        types = self._grid["Types"][cell_offset:cell_offset + num_cells]
        return offsets, connectivity, types

    def read_point_data(self, name: str, step: int,
                        rows: npt.NDArray[np.integer] | None = None) -> npt.NDArray[np.float64]:
        """Point data ``name`` at ``step``, of shape (points, components); only ``rows`` if given. Raises if
        ``name`` was not written at ``step``."""
        self._check_written("Point", name, step)
        offset = self._steps["PointDataOffsets"][name][step]
        num = self._grid["NumberOfPoints"][self._part(step)]
        return _read(self._grid["PointData"][name], offset, num, rows)

    def read_cell_data(self, name: str, step: int,
                       rows: npt.NDArray[np.integer] | None = None) -> npt.NDArray[np.float64]:
        """Cell data ``name`` at ``step``, of shape (cells, components); only ``rows`` if given. Raises if ``name``
        was not written at ``step``."""
        self._check_written("Cell", name, step)
        offset = self._steps["CellDataOffsets"][name][step]
        num = self._grid["NumberOfCells"][self._part(step)]
        return _read(self._grid["CellData"][name], offset, num, rows)


def _read(dataset: h5py.Dataset, offset: int, num: int,
          rows: npt.NDArray[np.integer] | None) -> npt.NDArray[np.float64]:
    if rows is None:
        values = dataset[offset:offset + num]
    elif len(rows) == 0:
        values = np.empty((0,) + dataset.shape[1:], dtype=dataset.dtype)
    else:
        rows = np.asarray(rows)
        lo, hi = int(np.min(rows)), int(np.max(rows)) + 1
        if len(rows) < _SPARSE_READ_RATIO * (hi - lo):
            # h5py needs increasing, unique indices
            unique, inverse = np.unique(rows, return_inverse=True)
            values = dataset[offset + unique][inverse]
        else:
            values = dataset[offset + lo:offset + hi][rows - lo]
    # Not reshape(len(values), -1): numpy cannot infer the -1 of an empty array, which a rank that owns none of the
    # nodes (e.g. no solid) reads
    return values.reshape(len(values), int(np.prod(dataset.shape[1:], dtype=int)))


@dataclass(frozen=True)
class Step:
    """A step of a run: its time, the file it is read from (index into the file list) and its index there."""

    time: float
    file: int
    index: int


def time_series(files: Sequence[VTKHDFFile], names: Iterable[str] | None = None) -> list[Step]:
    """The steps of a run written to ``files`` in time order: the steps of each file at which every one of the
    arrays ``names`` was written, or without ``names``, the steps that hold data (see
    :py:meth:`VTKHDFFile.data_steps`). Where files overlap in time, the later file takes over from its first such
    step. Times within :py:func:`time_tolerance` of the files' steps are the same."""
    names = None if names is None else list(names)
    written = [f.data_steps(names) for f in files]
    for f, steps in zip(files, written):
        if len(steps) == 0:
            raise ValueError(f"{f.path} has no step with {'data' if names is None else ', '.join(names)}")
    starts = [f.times[steps[0]] for f, steps in zip(files, written)]
    tol = time_tolerance(*(f.times[steps] for f, steps in zip(files, written)))
    if np.any(np.diff(starts) <= tol):
        raise ValueError(f"{[str(f.path) for f in files]} don't start in increasing time order: are the files "
                         "given in time order?")
    run: list[Step] = []
    for k, (f, steps) in enumerate(zip(files, written)):
        end = starts[k + 1] if k + 1 < len(files) else np.inf
        run.extend(Step(float(f.times[i]), k, int(i)) for i in steps if f.times[i] < end - tol)
    if np.any(np.diff([s.time for s in run]) <= 0):
        raise ValueError(f"The steps of {[str(f.path) for f in files]} are not in increasing time order")
    return run


def select_steps(steps: Sequence[Step], start: float | None = None, end: float | None = None,
                 stride: int = 1) -> list[Step]:
    """Every ``stride``-th of ``steps`` with ``start <= t <= end``, up to :py:func:`time_tolerance` of the steps."""
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError(f"The stride must be a positive integer, not {stride!r}")
    if start is not None and end is not None and start > end:
        raise ValueError(f"The start time {start:g} is after the end time {end:g}")
    tol = time_tolerance([s.time for s in steps])
    selected = [s for s in steps
                if (start is None or s.time >= start - tol) and (end is None or s.time <= end + tol)]
    return selected[::stride]


class PointMatcher:
    """Finds the index of each of the ``reference`` points among other points given in chunks, so that a file's
    points can be matched without holding them all: the search tree is built over ``reference`` only.

    A reference point matches the nearest point within ``tol``; :py:attr:`index` is -1 for those without one.
    """

    def __init__(self, reference: npt.NDArray[np.floating], tol: float):
        self._tree = cKDTree(reference) if len(reference) else None
        # query's distance_upper_bound excludes points at exactly that distance, and is compared squared, so it
        # is kept above tol and away from underflow; matches farther than tol are dropped in add
        self._tol = tol
        self._bound = max(float(np.nextafter(tol, np.inf)), 1e-150)
        self.index = np.full(len(reference), -1, dtype=np.int64)
        self._distance = np.full(len(reference), np.inf)

    def add(self, start: int, points: npt.NDArray[np.floating]) -> None:
        """Points ``start``, ``start + 1``, ... of the points to match against."""
        if self._tree is None or len(points) == 0:
            return
        distance, nearest = self._tree.query(points, distance_upper_bound=self._bound)
        found = distance <= self._tol
        distance, nearest, rows = distance[found], nearest[found], start + np.flatnonzero(found)
        np.minimum.at(self._distance, nearest, distance)
        closest = distance == self._distance[nearest]
        self.index[nearest[closest]] = rows[closest]

    @property
    def num_unmatched(self) -> int:
        return int(np.count_nonzero(self.index < 0))


def match_points(reference: npt.NDArray[np.floating], points: npt.NDArray[np.floating],
                 rtol: float = 1e-8) -> npt.NDArray[np.int64]:
    """The index in ``points`` of each point of ``reference``. Raises if one has no match within ``rtol`` times
    the size of ``points``' bounding box. To match against a file's points in chunks, or on several ranks, see
    :py:class:`PointMatcher` and
    :py:func:`vasp.postprocessing.postprocessing_fenicsx.fsi_output.match_points_collective`."""
    if reference.shape == points.shape and np.array_equal(reference, points):
        return np.arange(len(points), dtype=np.int64)
    tol = rtol * float(np.linalg.norm(np.ptp(points, axis=0))) if len(points) else 0.0
    matcher = PointMatcher(reference, tol)
    matcher.add(0, points)
    if matcher.num_unmatched:
        raise ValueError(f"{matcher.num_unmatched} points have no match within {tol:.3g}: are the files from the "
                         "same mesh?")
    return matcher.index
