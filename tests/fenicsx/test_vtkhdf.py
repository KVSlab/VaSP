# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
import shutil
from pathlib import Path

import dolfinx
import h5py
import io4dolfinx
import numpy as np
import pytest
from mpi4py import MPI

from vasp.postprocessing.vtkhdf import Step, VTKHDFFile, _read, match_points, select_steps, time_series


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


def test_read_no_rows(shared_tmp_path):
    """No rows, as a rank without any node of the solid asks for, give an empty array with the field's number of
    components, as does a step without points."""
    path = shared_tmp_path / f"empty_{MPI.COMM_WORLD.rank}.h5"
    with h5py.File(path, "w") as f:
        for shape, components in (((4,), 1), ((4, 1), 1), ((4, 3), 3), ((4, 3, 3), 9)):
            dataset = f.create_dataset(f"u{len(shape)}_{components}", data=np.ones(shape))
            assert _read(dataset, 0, 4, np.array([], dtype=np.int64)).shape == (0, components)
            assert _read(dataset, 0, 0, None).shape == (0, components)
            assert _read(dataset, 0, 4, np.array([2, 0])).shape == (2, components)
            assert _read(dataset, 0, 4, None).shape == (4, components)


def test_match_points_across_files(cylinder_run, shared_tmp_path, permute_points):
    source = cylinder_run / "fsi.vtkhdf"
    target = shared_tmp_path / "permuted.vtkhdf"
    if MPI.COMM_WORLD.rank == 0:
        permute_points(source, target)
    MPI.COMM_WORLD.barrier()
    with VTKHDFFile(source) as a, VTKHDFFile(target) as b:
        index = match_points(a.points(), b.points())
        np.testing.assert_array_equal(b.read_point_data("velocity", 2)[index], a.read_point_data("velocity", 2))
        np.testing.assert_array_equal(match_points(a.points(), b.points(), rtol=0), index)  # exact matches only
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


def _write_sparse_fields(path, comm) -> None:
    """A file as io4dolfinx writes it with the mesh at t = 0, before any data: the point data u at 0.1 and 0.2, w
    only at 0.2 and the cell data c only at 0.1."""
    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    io4dolfinx.write_mesh(path, mesh, time=0.0, backend="vtkhdf")
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u, w = dolfinx.fem.Function(V, name="u"), dolfinx.fem.Function(V, name="w")
    c = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0)), name="c")

    def write(f, t, value, cell_data=False):
        f.x.array[:] = value
        writer = io4dolfinx.write_cell_data if cell_data else io4dolfinx.write_point_data
        writer(path, f, time=t, mode=io4dolfinx.FileMode.append, backend_args=None, backend="vtkhdf")

    write(u, 0.1, 1.0)
    write(c, 0.1, 3.0, cell_data=True)
    write(u, 0.2, 2.0)
    write(w, 0.2, 7.0)


def test_steps_without_data(shared_tmp_path):
    """Only the steps an array was written at are read: the mesh's step at t = 0 and the steps a field skipped
    hold no data, although io4dolfinx points them at the data of another step."""
    comm = MPI.COMM_WORLD
    path = shared_tmp_path / "sparse.vtkhdf"
    _write_sparse_fields(path, comm)
    with VTKHDFFile(path) as f:
        np.testing.assert_allclose(f.times, [0.0, 0.1, 0.2])
        assert f.point_data_steps("u").tolist() == [1, 2] and f.point_data_steps("w").tolist() == [2]
        assert f.cell_data_steps("c").tolist() == [1]
        assert f.data_steps(["u", "c"]).tolist() == [1] and f.data_steps().tolist() == [1, 2]
        assert np.all(f.read_point_data("u", 1) == 1.0) and np.all(f.read_point_data("u", 2) == 2.0)
        assert np.all(f.read_cell_data("c", 1) == 3.0)
        for read, name, step in ((f.read_point_data, "u", 0), (f.read_point_data, "w", 1),
                                 (f.read_cell_data, "c", 2), (f.read_cell_data, "c", -1)):
            with pytest.raises(ValueError, match=f"no (point|cell) data '{name}' at step"):
                read(name, step)
        with pytest.raises(KeyError, match="no point data 'v'"):
            f.point_data_steps("v")

        assert [s.index for s in time_series([f])] == [1, 2]
        assert [s.index for s in time_series([f], ["w"])] == [2]
        with pytest.raises(ValueError, match="no step with w, c"):
            time_series([f], ["w", "c"])


class _Times:
    """A stand-in for a VTKHDFFile with data at the steps ``times``."""

    def __init__(self, times, path: str):
        self.times, self.path = np.asarray(times), Path(path)

    def data_steps(self, names=None):
        return np.arange(len(self.times))


def test_times_accumulated_by_time_steps():
    """Times accumulated by t += dt drift by far more than round-off, but are still matched to the time step."""
    dt, t, times = 1e-5, 0.0, []
    for _ in range(95_100):
        t += dt
        times.append(t)
    assert 1e-12 < 0.951 - times[-1] < 1e-11
    steps = time_series([_Times(times, "run.vtkhdf")])
    assert select_steps(steps, start=0.951) == [steps[-1]] and select_steps(steps, end=0.951)[-1] == steps[-1]
    assert len(select_steps(steps, start=0.95, end=0.951)) == 101

    # A restart from t = 0.951, with its times computed afresh, takes over from the earlier file's 0.951
    restart = _Times(0.951 + dt * np.arange(5), "restart.vtkhdf")
    run = time_series([_Times(times, "run.vtkhdf"), restart])
    assert len(run) == 95_099 + 5 and run[95_098] == steps[-2] and run[95_099] == Step(0.951, 1, 0)


def test_select_steps_refuses_bad_windows():
    steps = [Step(0.1 * k, 0, k) for k in range(5)]
    assert select_steps(steps, 0.1, 0.1) == [steps[1]]
    for stride in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="stride must be a positive integer"):
            select_steps(steps, stride=stride)
    with pytest.raises(ValueError, match="after the end time"):
        select_steps(steps, start=0.3, end=0.2)
