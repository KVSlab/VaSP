# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Read io4dolfinx VTKHDF output with h5py alone, for the tools that don't use dolfinx.

io4dolfinx orders the points of a file by the partition of the run that wrote it, so the same mesh written on
different numbers of ranks has its points in different orders. Points are therefore matched between files by
their coordinates (:py:func:`match_points`), never by index.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

# Read rows one by one (an h5py point selection) instead of the block that spans them below this fill ratio
_SPARSE_READ_RATIO = 1 / 64


class VTKHDFFile:
    """One VTKHDF file, opened read-only. ``block`` is the unstructured grid to read, ``mesh`` for io4dolfinx."""

    def __init__(self, path: str | Path, block: str = "mesh"):
        self.path = Path(path)
        self._file = h5py.File(self.path, "r")
        root = self._file["VTKHDF"]
        self._grid = root[block]
        # io4dolfinx writes Steps in each block of a multiblock file and links /VTKHDF/Steps to the first block's;
        # the root's is the fallback for other writers
        self._steps = self._grid["Steps"] if "Steps" in self._grid else root["Steps"]
        self.times: npt.NDArray[np.float64] = self._steps["Values"][:]
        # The reader takes each step to be one piece (part), as io4dolfinx writes it, gathered from all ranks
        parts = self._steps["NumberOfParts"][:] if "NumberOfParts" in self._steps else np.ones(1)
        if np.any(parts != 1):
            self.close()
            raise ValueError(f"{self.path}: block '{block}' has {int(parts.max())} parts at a step; only files with "
                             "one part per step, as io4dolfinx writes them, can be read")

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

    def _part(self, step: int) -> int:
        """Index of the part of ``step`` in NumberOfPoints, NumberOfCells and NumberOfConnectivityIds."""
        return int(self._steps["PartOffsets"][step]) if "PartOffsets" in self._steps else step

    def points(self, step: int = 0) -> npt.NDArray[np.float64]:
        offset = self._steps["PointOffsets"][step]
        return self._grid["Points"][offset:offset + self._grid["NumberOfPoints"][self._part(step)]]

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
        """Point data ``name`` at ``step``, of shape (points, components); only ``rows`` if given."""
        offset = self._steps["PointDataOffsets"][name][step]
        num = self._grid["NumberOfPoints"][self._part(step)]
        return _read(self._grid["PointData"][name], offset, num, rows)

    def read_cell_data(self, name: str, step: int,
                       rows: npt.NDArray[np.integer] | None = None) -> npt.NDArray[np.float64]:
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
        lo, hi = int(rows.min()), int(rows.max()) + 1
        if len(rows) < _SPARSE_READ_RATIO * (hi - lo):
            # h5py needs increasing, unique indices
            unique, inverse = np.unique(rows, return_inverse=True)
            values = dataset[offset + unique][inverse]
        else:
            values = dataset[offset + lo:offset + hi][rows - lo]
    return values.reshape(len(values), -1)


@dataclass(frozen=True)
class Step:
    """A step of a run: its time, the file it is read from (index into the file list) and its index there."""

    time: float
    file: int
    index: int


def time_series(files: Sequence[VTKHDFFile]) -> list[Step]:
    """The steps of a run written to ``files`` in time order. Where files overlap in time, the later file takes
    over from its first step."""
    starts = [f.times[0] for f in files]
    if np.any(np.diff(starts) <= 0):
        raise ValueError(f"{[str(f.path) for f in files]} don't start in increasing time order: are the files "
                         "given in time order?")
    steps: list[Step] = []
    for k, f in enumerate(files):
        end = files[k + 1].times[0] if k + 1 < len(files) else np.inf
        steps.extend(Step(float(t), k, i) for i, t in enumerate(f.times)
                     if t < end and not np.isclose(t, end, rtol=1e-12, atol=0))
    if np.any(np.diff([s.time for s in steps]) <= 0):
        raise ValueError(f"The steps of {[str(f.path) for f in files]} are not in increasing time order")
    return steps


def select_steps(steps: Sequence[Step], start: float | None = None, end: float | None = None,
                 stride: int = 1) -> list[Step]:
    """Every ``stride``-th of ``steps`` with ``start <= t <= end``."""
    selected = [s for s in steps
                if (start is None or s.time >= start - 1e-12) and (end is None or s.time <= end + 1e-12)]
    return selected[::stride]


def match_points(reference: npt.NDArray[np.floating], points: npt.NDArray[np.floating],
                 rtol: float = 1e-8) -> npt.NDArray[np.int64]:
    """The index in ``points`` of each point of ``reference``. Raises if one has no match within ``rtol`` times
    the size of ``points``' bounding box."""
    if reference.shape == points.shape and np.array_equal(reference, points):
        return np.arange(len(points), dtype=np.int64)
    distance, index = cKDTree(points).query(reference)
    tol = rtol * np.linalg.norm(points.max(axis=0) - points.min(axis=0))
    if len(distance) and distance.max() > tol:
        raise ValueError(f"{np.count_nonzero(distance > tol)} points have no match within {tol:.3g}: are the files "
                         "from the same mesh?")
    return index.astype(np.int64)
