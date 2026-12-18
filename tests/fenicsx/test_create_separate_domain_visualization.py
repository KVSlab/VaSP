# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
import json

import h5py
import numpy as np
import pytest
from mpi4py import MPI

from vasp.postprocessing.postprocessing_fenicsx.create_separate_domain_visualization import main
from vasp.postprocessing.vtkhdf import VTKHDFFile, match_points


def _check_against_run(written: VTKHDFFile, run: VTKHDFFile, num_cells: int, fields: list[str],
                       run_steps: list[int]):
    """The written file has ``num_cells`` cells and exactly the run's values at its points."""
    assert len(written.cells()[2]) == num_cells
    rows = match_points(written.points(), run.points(), rtol=0)
    assert sorted(written.point_data_names) == sorted(fields)
    np.testing.assert_allclose(written.times, run.times[run_steps], rtol=0, atol=0)
    for name in fields:
        for k, step in enumerate(run_steps):
            np.testing.assert_array_equal(written.read_point_data(name, k), run.read_point_data(name, step, rows))


def test_fluid_and_solid(cylinder_run, shared_tmp_path):
    output = shared_tmp_path / "viz"
    main(["--folder", str(cylinder_run), "--output", str(output), "--solid-fields", "displacement", "velocity"])
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        with VTKHDFFile(cylinder_run / "fsi.vtkhdf") as run, VTKHDFFile(output / "fluid.vtkhdf") as fluid, \
                VTKHDFFile(output / "solid.vtkhdf") as solid:
            _check_against_run(fluid, run, 1128, ["velocity", "pressure"], [0, 1, 2])
            _check_against_run(solid, run, 519, ["displacement", "velocity"], [0, 1, 2])
        with h5py.File(output / "solid.vtkhdf", "r") as f:
            assert "mesh_domains" not in f["VTKHDF"]  # one solid tag


def test_several_solid_tags(cylinder_run, shared_tmp_path):
    """A solid of several cell tags (materials) keeps them as cell tags. Here both of the cylinder's tags."""
    parameters = shared_tmp_path / "two_materials.json"
    if MPI.COMM_WORLD.rank == 0:
        prm = json.loads((cylinder_run / "parameters.json").read_text())
        prm["solid_materials"] = [dict(prm["solid_materials"][0], cell_tag=tag) for tag in (1, 2)]
        parameters.write_text(json.dumps(prm))
    MPI.COMM_WORLD.barrier()
    output = shared_tmp_path / "viz_materials"
    main(["--folder", str(cylinder_run), "--parameters", str(parameters), "--output", str(output),
          "--fluid-fields"])
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        with h5py.File(output / "solid.vtkhdf", "r") as f:
            tags = f["VTKHDF/mesh_domains/CellData/domains"][:]
        assert np.count_nonzero(tags == 1) == 1128 and np.count_nonzero(tags == 2) == 519


def test_time_window_and_restart(cylinder_run, shared_tmp_path, permute_points):
    """Steps of a restarted run (a second file, points in another order) and a time window with a stride."""
    source = cylinder_run / "fsi.vtkhdf"
    later = shared_tmp_path / "later.vtkhdf"
    if MPI.COMM_WORLD.rank == 0:
        permute_points(source, later, seed=5)
        with h5py.File(later, "r+") as f:
            f["VTKHDF/Steps/Values"][:] += 0.0025  # 0.0035, 0.0045, 0.0055
    MPI.COMM_WORLD.barrier()
    output = shared_tmp_path / "viz_restart"
    main(["--input", str(source), str(later), "--parameters", str(cylinder_run / "parameters.json"),
          "--output", str(output), "-st", "0.002", "-et", "0.006", "--stride", "2", "--fluid-fields",
          "--solid-fields", "displacement"])
    MPI.COMM_WORLD.barrier()
    if MPI.COMM_WORLD.rank == 0:
        assert not (output / "fluid.vtkhdf").exists()
        # Of 0.002, 0.003, 0.0035 (the first step of the later file), 0.0045 and 0.0055
        with VTKHDFFile(source) as run, VTKHDFFile(output / "solid.vtkhdf") as solid:
            np.testing.assert_allclose(solid.times, [0.002, 0.0035, 0.0055], rtol=1e-12)
            rows = match_points(solid.points(), run.points(), rtol=0)
            for k, step in enumerate([1, 0, 2]):
                np.testing.assert_array_equal(solid.read_point_data("displacement", k),
                                              run.read_point_data("displacement", step, rows))


def test_missing_cell_tag(cylinder_run, shared_tmp_path):
    """A cell tag that no cell has (a typo in parameters.json) is refused on every rank, and nothing is written."""
    parameters = shared_tmp_path / "missing_tag.json"
    if MPI.COMM_WORLD.rank == 0:
        prm = json.loads((cylinder_run / "parameters.json").read_text())
        prm["solid_materials"] = [dict(prm["solid_materials"][0], cell_tag=9)]
        parameters.write_text(json.dumps(prm))
    MPI.COMM_WORLD.barrier()
    output = shared_tmp_path / "viz_missing_tag"
    with pytest.raises(ValueError, match=r"No cells have the solid cell tags \[9\]"):
        main(["--folder", str(cylinder_run), "--parameters", str(parameters), "--output", str(output)])
    MPI.COMM_WORLD.barrier()
    assert not (output / "fluid.vtkhdf").exists() and not (output / "solid.vtkhdf").exists()
