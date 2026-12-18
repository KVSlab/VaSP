# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
import shutil

import h5py
import io4dolfinx
import numpy as np
import pytest
from mpi4py import MPI

from vasp.postprocessing.vtkhdf import VTKHDFFile, match_points, time_series


def test_read_point_data_as_io4dolfinx(cylinder_run):
    """Rows by input index give what io4dolfinx reads, on any number of ranks."""
    path = cylinder_run / "fsi.vtkhdf"
    with VTKHDFFile(path) as f:
        assert set(f.point_data_names) == {"displacement", "velocity", "pressure"}
        mesh = io4dolfinx.read_mesh(path, MPI.COMM_WORLD, backend="vtkhdf", time=f.times[0])
        rows = np.asarray(mesh.geometry.input_global_indices)
        np.testing.assert_array_equal(f.points()[rows], mesh.geometry.x)
        for name in f.point_data_names:
            u = io4dolfinx.read_point_data(path, name, mesh, time=f.times[-1], backend="vtkhdf")
            values = f.read_point_data(name, len(f.times) - 1, rows)
            np.testing.assert_array_equal(values.ravel(), u.x.array)
            # A few rows, read one by one
            np.testing.assert_array_equal(f.read_point_data(name, 1, rows[:3]),
                                          f.read_point_data(name, 1)[rows[:3]])

        offsets, connectivity, types = f.cells()
        assert np.all(types == 71) and np.all(np.diff(offsets) == 10)  # VTK_LAGRANGE_TETRAHEDRON of degree 2
        assert len(connectivity) == offsets[-1] - offsets[0]


def test_match_points_across_files(cylinder_run, shared_tmp_path, permute_points):
    source = cylinder_run / "fsi.vtkhdf"
    target = shared_tmp_path / "permuted.vtkhdf"
    if MPI.COMM_WORLD.rank == 0:
        permute_points(source, target)
    MPI.COMM_WORLD.barrier()
    with VTKHDFFile(source) as a, VTKHDFFile(target) as b:
        index = match_points(a.points(), b.points())
        np.testing.assert_array_equal(b.read_point_data("velocity", 2)[index], a.read_point_data("velocity", 2))
        with pytest.raises(ValueError, match="no match"):
            match_points(a.points() + 1e-3, b.points())


def test_time_series_of_restarted_run(cylinder_run, shared_tmp_path):
    """A later file takes over from its first step, and files out of time order are refused."""
    source = cylinder_run / "fsi.vtkhdf"
    later = shared_tmp_path / "later.vtkhdf"
    if MPI.COMM_WORLD.rank == 0:
        shutil.copy(source, later)
        with h5py.File(later, "r+") as f:
            f["VTKHDF/Steps/Values"][:] += 0.0015  # 0.0025, 0.0035, 0.0045
    MPI.COMM_WORLD.barrier()
    with VTKHDFFile(source) as a, VTKHDFFile(later) as b:
        steps = time_series([a, b])
        assert [(s.file, s.index) for s in steps] == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
        np.testing.assert_allclose([s.time for s in steps], [0.001, 0.002, 0.0025, 0.0035, 0.0045])
        with pytest.raises(ValueError, match="time order"):
            time_series([b, a])


def test_refuse_more_than_one_part_per_step(cylinder_run, shared_tmp_path):
    source = cylinder_run / "fsi.vtkhdf"
    target = shared_tmp_path / "parts.vtkhdf"
    if MPI.COMM_WORLD.rank == 0:
        shutil.copy(source, target)
        with h5py.File(target, "r+") as f:
            f["VTKHDF/Steps/NumberOfParts"][1] = 2
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ValueError, match="one part per step"):
        VTKHDFFile(target)
