# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
import shutil

import dolfinx
import h5py
import io4dolfinx
import numpy as np
import pytest
from mpi4py import MPI

from vasp.postprocessing.postprocessing_fenicsx.fsi_output import FSIOutput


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
