# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
import shutil

import dolfinx
import h5py
import io4dolfinx
import numpy as np
import pytest
import scifem.mesh
from mpi4py import MPI

from vasp.postprocessing.postprocessing_fenicsx.fsi_output import FSIOutput, match_points_collective
from vasp.postprocessing.vtkhdf import Step, VTKHDFFile


def test_read_as_io4dolfinx(cylinder_run):
    run = FSIOutput([cylinder_run / "fsi.vtkhdf"])
    assert [s.time for s in run.select_steps(start=0.0015)] == [0.002, 0.003]
    assert [s.time for s in run.select_steps(stride=2)] == [0.001, 0.003]
    step = run.steps[-1]
    v = dolfinx.fem.Function(run.function_space(3))
    run.read("velocity", step, v)
    expected = io4dolfinx.read_point_data(cylinder_run / "fsi.vtkhdf", "velocity", run.mesh, time=step.time,
                                          backend="vtkhdf")
    np.testing.assert_array_equal(v.x.array, expected.x.array)

    # On the fluid submesh, the values at the parent's nodes
    tdim = run.mesh.topology.dim
    fluid, _, _, nodes = dolfinx.mesh.create_submesh(run.mesh, tdim, run.cell_tags.find(1))
    v_fluid = dolfinx.fem.Function(run.function_space(3, fluid))
    run.read("velocity", step, v_fluid, nodes)
    np.testing.assert_array_equal(v_fluid.x.array.reshape(-1, 3), v.x.array.reshape(-1, 3)[nodes])
    run.close()


def test_read_restarted_run(cylinder_run, shared_tmp_path, permute_points):
    """Steps of a second file, with its points in another order and later times, land on the same nodes."""
    source = cylinder_run / "fsi.vtkhdf"
    later = shared_tmp_path / "later_permuted.vtkhdf"
    if MPI.COMM_WORLD.rank == 0:
        permute_points(source, later, seed=3)
        with h5py.File(later, "r+") as f:
            f["VTKHDF/Steps/Values"][:] += 0.0025  # 0.0035, ...
    MPI.COMM_WORLD.barrier()
    run = FSIOutput([source, later])
    assert [(s.file, s.index) for s in run.steps] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    a = dolfinx.fem.Function(run.function_space(3))
    b = dolfinx.fem.Function(run.function_space(3))
    for k in range(3):
        run.read("displacement", run.steps[k], a)
        run.read("displacement", run.steps[k + 3], b)
        np.testing.assert_array_equal(a.x.array, b.x.array)
    run.close()


def test_read_cells(cylinder_run, shared_tmp_path):
    """Cell data of a second file, with its cells in another order, lands on the same cells; a file with a cell
    the mesh does not have raises on every rank."""
    from vasp.postprocessing.postprocessing_fenicsx.compute_stress_strain import compute_stress_strain

    comm = MPI.COMM_WORLD
    compute_stress_strain([cylinder_run / "fsi.vtkhdf"], cylinder_run / "parameters.json", shared_tmp_path,
                          verbose=False)
    source = shared_tmp_path / "stress_strain.vtkhdf"
    later, broken = shared_tmp_path / "later.vtkhdf", shared_tmp_path / "broken.vtkhdf"
    if comm.rank == 0:
        for target in (later, broken):
            shutil.copy(source, target)
            with h5py.File(target, "r+") as f:
                f["VTKHDF/Steps/Values"][:] += 0.0025
                grid = f["VTKHDF/mesh"]
                cells = grid["Connectivity"][:].reshape(len(grid["Types"]), -1)  # all of one type
                if target == later:
                    perm = np.random.default_rng(0).permutation(len(cells))
                    grid["Connectivity"][:] = cells[perm].ravel()
                    for data in grid["CellData"].values():
                        values = data[:].reshape(-1, len(cells), data.shape[1])
                        data[:] = values[:, perm].reshape(data.shape)
                else:
                    cells[0] = cells[1]
                    grid["Connectivity"][:] = cells.ravel()
    comm.barrier()
    run = FSIOutput([source, later])
    a = dolfinx.fem.Function(dolfinx.fem.functionspace(run.mesh, ("DG", 0, (9,))))
    b = dolfinx.fem.Function(a.function_space)
    for k in range(len(run.steps) // 2):
        run.read_cells("TrueStress", run.steps[k], a)
        run.read_cells("TrueStress", run.steps[k + len(run.steps) // 2], b)
        np.testing.assert_array_equal(a.x.array, b.x.array)
    assert np.abs(a.x.array).max() > 0
    run.close()

    run = FSIOutput([source, broken])
    with pytest.raises(ValueError, match="cells have no match"):  # on every rank: else the next collective hangs
        run.read_cells("TrueStress", run.steps[-1], a)
    comm.barrier()
    run.close()


def test_restart_with_the_mesh_at_the_restart_time(cylinder_run, shared_tmp_path):
    """A restarted run writes its mesh at the restart time and its data only after it. The earlier file's data at
    the restart time is kept, and the later file's step without data is neither used nor read."""
    comm = MPI.COMM_WORLD
    source = cylinder_run / "fsi.vtkhdf"
    later = shared_tmp_path / "restart.vtkhdf"
    mesh = io4dolfinx.read_mesh(source, comm, backend="vtkhdf", time=0.001)
    io4dolfinx.write_mesh(later, mesh, time=0.002, backend="vtkhdf")
    for t in (0.003, 0.004):
        for name, size in (("displacement", 3), ("velocity", 3), ("pressure", 1)):
            u = dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh, size), name=name)
            u.interpolate(lambda x: t * x[:size])
            io4dolfinx.write_point_data(later, u, time=t, mode=io4dolfinx.FileMode.append, backend_args=None,
                                        backend="vtkhdf")

    run = FSIOutput([source, later])
    assert [(s.file, s.index) for s in run.steps] == [(0, 0), (0, 1), (1, 1), (1, 2)]
    np.testing.assert_allclose([s.time for s in run.steps], [0.001, 0.002, 0.003, 0.004])
    d = dolfinx.fem.Function(run.function_space(3))
    run.read("displacement", run.steps[1], d)
    expected = io4dolfinx.read_point_data(source, "displacement", run.mesh, time=0.002, backend="vtkhdf")
    np.testing.assert_array_equal(d.x.array, expected.x.array)
    for step in run.steps[2:]:
        run.read("displacement", step, d)
        np.testing.assert_allclose(d.x.array.reshape(-1, 3), step.time * run.mesh.geometry.x, rtol=0,
                                   atol=1e-12 * step.time)
    with pytest.raises(ValueError, match="no point data 'displacement' at step 0"):
        run.read("displacement", Step(0.002, 1, 0), d)
    run.close()


def test_match_points_collective(cylinder_run):
    """Points are matched against a file's points read in chunks, and a point without a match on one rank makes
    every rank raise, instead of leaving the others to hang in the next collective call."""
    comm = MPI.COMM_WORLD
    with VTKHDFFile(cylinder_run / "fsi.vtkhdf") as f:
        points = f.points()
        mine = np.random.default_rng(comm.rank).permutation(len(points))[comm.rank::comm.size]

        def read(start, stop):
            return f.points(start=start, stop=stop)

        index = match_points_collective(comm, points[mine], f.num_points(), read, chunk_size=100)
        np.testing.assert_array_equal(index, mine)
        assert len(match_points_collective(comm, points[:0], f.num_points(), read)) == 0

        moved = points[mine]
        if comm.rank == 0:
            moved[0] += 1e-3
        with pytest.raises(ValueError, match="^1 points have no match"):
            match_points_collective(comm, moved, f.num_points(), read, chunk_size=1000)
