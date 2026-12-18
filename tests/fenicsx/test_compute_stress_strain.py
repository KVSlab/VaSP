# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
import json
from pathlib import Path

import dolfinx
import io4dolfinx
import numpy as np
import pytest
import scifem.mesh
from fenicsx_compat.mesh import reconstruct_mesh
from mpi4py import MPI

from vasp.postprocessing.postprocessing_fenicsx.compute_stress_strain import (AVERAGE_NAME, OUTPUT_NAME,
                                                                              compute_stress_strain, main)
from vasp.postprocessing.vtkhdf import VTKHDFFile

MU, LAMBDA = 3.4e5, 3.1e6
MATERIALS = {
    "StVenantKirchhoff": {"mu_s": MU, "lambda_s": LAMBDA},
    "NeoHookean": {"mu_s": MU, "lambda_s": LAMBDA},
    "MooneyRivlin": {"mu_s": MU, "lambda_s": LAMBDA, "C01": 2.0e4, "C10": 1.0e5, "C11": 3.0e4},
    "Gent": {"mu_s": MU, "Jm": 2.5},
}


def expected_second_piola_kirchhoff(F: np.ndarray, model: str, m: dict) -> np.ndarray:
    """S = 2 dW/dC of each model, derived by hand."""
    eye = np.eye(3)
    C = F.T @ F
    Ci = np.linalg.inv(C)
    J = np.linalg.det(F)
    I1 = np.trace(C)
    I2 = (I1 ** 2 - np.trace(C @ C)) / 2
    if model == "StVenantKirchhoff":
        E = (C - eye) / 2
        return m["lambda_s"] * np.trace(E) * eye + 2 * m["mu_s"] * E
    if model == "NeoHookean":
        return m["mu_s"] * (eye - Ci) + m["lambda_s"] * J * (J - 1) * Ci
    if model == "MooneyRivlin":
        I1b, I2b = J ** (-2 / 3) * I1, J ** (-4 / 3) * I2
        dI1b = J ** (-2 / 3) * (eye - I1 / 3 * Ci)
        dI2b = J ** (-4 / 3) * (I1 * eye - C - 2 / 3 * I2 * Ci)
        K = m["lambda_s"] + 2 * m["mu_s"] / 3
        return (2 * (m["C10"] + m["C11"] * (I2b - 3)) * dI1b + 2 * (m["C01"] + m["C11"] * (I1b - 3)) * dI2b
                + K * (J - 1) * J * Ci)
    assert model == "Gent"
    return m["mu_s"] * m["Jm"] / (m["Jm"] - I1 + 3) * eye - m["mu_s"] * Ci


G = np.array([[0.04, 0.01, -0.02], [0.03, -0.02, 0.015], [-0.01, 0.025, 0.05]])
A = 0.05


def displacement(t: float, x: np.ndarray) -> np.ndarray:
    """``t (G X + A (y z, z x, x y))``: quadratic, so exact in P2, with ``F`` linear in ``X``."""
    return t * (G @ x + A * np.array([x[1] * x[2], x[2] * x[0], x[0] * x[1]]))


def deformation_gradient(t: float, x: np.ndarray) -> np.ndarray:
    """``F`` at the points ``x`` (shape (n, 3)), shape (n, 3, 3)."""
    grad_q = np.zeros((len(x), 3, 3))
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        grad_q[:, i, j] = x[:, k]
    return np.eye(3) + t * (G + A * grad_q)


def write_run(folder: Path, materials: list[dict], times: list[float], comm: MPI.Comm) -> None:
    """A unit cube with a fluid (tag 1) and solid slabs (tags 2, 3, ...) in x, on a degree-2 mesh, with
    :py:func:`displacement`."""
    mesh = reconstruct_mesh(dolfinx.mesh.create_unit_cube(comm, 3, 3, 3), 2)
    tdim = mesh.topology.dim
    num_cells = mesh.topology.index_map(tdim).size_local
    cells = np.arange(num_cells, dtype=np.int32)
    x_mid = dolfinx.mesh.compute_midpoints(mesh, tdim, cells)[:, 0]
    num_slabs = len(materials) + 1
    tags = 1 + np.minimum((x_mid * num_slabs).astype(np.int32), num_slabs - 1)
    cell_tags = dolfinx.mesh.meshtags(mesh, tdim, cells, tags)
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    facet_tags = dolfinx.mesh.meshtags(mesh, tdim - 1, facets, np.full_like(facets, 7))

    path = folder / "fsi.vtkhdf"
    io4dolfinx.write_mesh(path, mesh, time=times[0], backend="vtkhdf")
    io4dolfinx.write_meshtags(path, mesh, cell_tags, meshtag_name="domains", backend="vtkhdf")
    io4dolfinx.write_meshtags(path, mesh, facet_tags, meshtag_name="boundaries", backend="vtkhdf")
    d = dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh, 3), name="displacement")
    for t in times:
        d.interpolate(lambda x: displacement(t, x))
        io4dolfinx.write_point_data(path, d, time=t, mode=io4dolfinx.FileMode.append, backend_args=None,
                                    backend="vtkhdf")
    if comm.rank == 0:
        (folder / "parameters.json").write_text(json.dumps({
            "rho_f": 1000.0, "mu_f": 0.0035, "cell_tags": {"fluid": 1, "solid": 2},
            "facet_tags": {"inlet": 1, "outlets": [2], "solid_ends": 3, "fsi": 4, "outer_wall": 7},
            "solid_materials": [dict(cell_tag=2 + k, rho_s=1000.0, **m) for k, m in enumerate(materials)],
        }))
    comm.barrier()


def _midpoints(f: VTKHDFFile) -> np.ndarray:
    """The midpoint of each (straight) cell of an output file: the mean of its 4 vertices."""
    offsets, connectivity, _ = f.cells()
    return f.points()[connectivity[offsets[:-1, None] + np.arange(4)]].mean(axis=1)


def test_against_closed_form(shared_tmp_path):
    """Each material on its own slab, at uneven time steps. Each cell holds the closed-form stress and strain at
    its midpoint (DG0)."""
    comm = MPI.COMM_WORLD
    materials = [dict(model=model, **prm) for model, prm in MATERIALS.items()]
    times = [0.1, 0.2, 0.4, 0.5]
    write_run(shared_tmp_path, materials, times, comm)
    output = shared_tmp_path / "out"
    main(["--folder", str(shared_tmp_path), "--output", str(output), "--start-time", "0.15"])
    selected = times[1:]
    if comm.rank != 0:
        return

    with VTKHDFFile(output / OUTPUT_NAME) as f:
        np.testing.assert_allclose(f.times, selected)
        tags = f.read_cell_data("domains", 0).ravel()
        assert sorted(set(tags)) == [2, 3, 4, 5]
        x = _midpoints(f)
        assert len(x) == len(tags)

        max_principal = []
        for i, t in enumerate(selected):
            F = deformation_gradient(t, x)
            E = (np.transpose(F, (0, 2, 1)) @ F - np.eye(3)) / 2
            sigma = np.empty_like(F)
            for c in range(len(x)):
                m = materials[int(tags[c]) - 2]
                S = expected_second_piola_kirchhoff(F[c], m["model"], m)
                sigma[c] = F[c] @ S @ F[c].T / np.linalg.det(F[c])
            mps, mpe = np.linalg.eigvalsh(sigma)[:, -1], np.linalg.eigvalsh(E)[:, -1]
            np.testing.assert_allclose(f.read_cell_data("TrueStress", i).reshape(-1, 3, 3), sigma,
                                       rtol=1e-10, atol=1e-10 * np.abs(sigma).max())
            np.testing.assert_allclose(f.read_cell_data("GreenLagrangeStrain", i).reshape(-1, 3, 3), E,
                                       rtol=1e-10, atol=1e-14)
            np.testing.assert_allclose(f.read_cell_data("MaxPrincipalStress", i).ravel(), mps, rtol=1e-10)
            np.testing.assert_allclose(f.read_cell_data("MaxPrincipalStrain", i).ravel(), mpe, rtol=1e-10)
            max_principal.append((mps, mpe))

    with VTKHDFFile(output / AVERAGE_NAME) as f:
        np.testing.assert_allclose(f.times, selected[-1:])  # as vaspx-compute-hemo's indices
        np.testing.assert_allclose(_midpoints(f), x)
        s_avg, e_avg = np.trapezoid(np.array(max_principal), selected, axis=0) / (selected[-1] - selected[0])
        np.testing.assert_allclose(f.read_cell_data("MaxPrincipalStress_avg", 0).ravel(), s_avg, rtol=1e-10)
        np.testing.assert_allclose(f.read_cell_data("MaxPrincipalStrain_avg", 0).ravel(), e_avg, rtol=1e-10)


def test_unknown_material(shared_tmp_path):
    write_run(shared_tmp_path, [{"model": "Hookean", "mu_s": 1.0}], [0.1], MPI.COMM_WORLD)
    with pytest.raises(ValueError, match="Unknown material model"):
        compute_stress_strain([shared_tmp_path / "fsi.vtkhdf"], shared_tmp_path / "parameters.json",
                              shared_tmp_path / "out", verbose=False)


def test_turtlefsi_names(shared_tmp_path):
    """turtleFSI's StVenantKirchoff and StVenantKirchoffEnergy are St Venant-Kirchhoff."""
    comm = MPI.COMM_WORLD
    materials = [dict(model=model, **MATERIALS["StVenantKirchhoff"])
                 for model in ("StVenantKirchoff", "StVenantKirchoffEnergy")]
    write_run(shared_tmp_path, materials, [0.5], comm)
    output = shared_tmp_path / "out"
    compute_stress_strain([shared_tmp_path / "fsi.vtkhdf"], shared_tmp_path / "parameters.json", output,
                          verbose=False)
    if comm.rank != 0:
        return
    with VTKHDFFile(output / OUTPUT_NAME) as f:
        tags = f.read_cell_data("domains", 0).ravel()
        assert sorted(set(tags)) == [2, 3]
        F = deformation_gradient(0.5, _midpoints(f))
        m = MATERIALS["StVenantKirchhoff"]
        sigma = np.array([F_c @ expected_second_piola_kirchhoff(F_c, "StVenantKirchhoff", m) @ F_c.T
                          / np.linalg.det(F_c) for F_c in F])
        np.testing.assert_allclose(f.read_cell_data("TrueStress", 0).reshape(-1, 3, 3), sigma,
                                   rtol=1e-10, atol=1e-10 * np.abs(sigma).max())


def test_2d_run(shared_tmp_path):
    """A 2D run, whose points VTKHDF stores in 3D, is refused on every rank."""
    comm = MPI.COMM_WORLD
    mesh = reconstruct_mesh(dolfinx.mesh.create_unit_square(comm, 3, 3), 2)
    num_cells = mesh.topology.index_map(2).size_local
    cells = np.arange(num_cells, dtype=np.int32)
    tags = np.where(dolfinx.mesh.compute_midpoints(mesh, 2, cells)[:, 0] < 0.5, 1, 2).astype(np.int32)
    path = shared_tmp_path / "fsi.vtkhdf"
    io4dolfinx.write_mesh(path, mesh, time=0.1, backend="vtkhdf")
    io4dolfinx.write_meshtags(path, mesh, dolfinx.mesh.meshtags(mesh, 2, cells, tags), meshtag_name="domains",
                              backend="vtkhdf")
    d = dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh, 2), name="displacement")
    d.interpolate(lambda x: 0.01 * x[:2])
    io4dolfinx.write_point_data(path, d, time=0.1, mode=io4dolfinx.FileMode.append, backend_args=None,
                                backend="vtkhdf")
    parameters = shared_tmp_path / "parameters.json"
    if comm.rank == 0:
        parameters.write_text(json.dumps({
            "rho_f": 1000.0, "mu_f": 0.0035, "cell_tags": {"fluid": 1, "solid": 2}, "facet_tags": {},
            "solid_materials": [{"cell_tag": 2, "model": "StVenantKirchhoff", "rho_s": 1000.0, "mu_s": MU,
                                 "lambda_s": LAMBDA}]}))
    comm.barrier()
    with pytest.raises(ValueError, match="3D runs only; this run's mesh has 2D cells"):
        compute_stress_strain([path], parameters, shared_tmp_path / "out", verbose=False)


def _by_cell(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    """The fields of each step in an order independent of the partition: by the cell midpoints."""
    with VTKHDFFile(path) as f:
        order = np.lexsort(_midpoints(f).T[::-1])
        return {f"{name}/{i}": f.read_cell_data(name, i)[order] for name in names for i in range(len(f.times))}


def test_cylinder(cylinder_run, shared_tmp_path):
    """Sanity of the stress and strain of the cylinder run, and the same values on any number of ranks."""
    comm = MPI.COMM_WORLD
    output = shared_tmp_path / "cylinder"
    compute_stress_strain([cylinder_run / "fsi.vtkhdf"], cylinder_run / "parameters.json", output, verbose=False)
    if comm.rank != 0:
        return
    names = ["TrueStress", "GreenLagrangeStrain", "MaxPrincipalStress", "MaxPrincipalStrain"]
    with VTKHDFFile(output / OUTPUT_NAME) as f:
        assert len(f.times) == 3
        num_cells = len(f.read_cell_data("domains", 0))
        assert np.all(f.read_cell_data("domains", 0) == 2)
        for i in range(3):
            sigma = f.read_cell_data("TrueStress", i).reshape(-1, 3, 3)
            E = f.read_cell_data("GreenLagrangeStrain", i).reshape(-1, 3, 3)
            assert len(sigma) == num_cells
            for tensor in (sigma, E):
                assert np.all(np.isfinite(tensor))
                np.testing.assert_allclose(tensor, np.transpose(tensor, (0, 2, 1)), atol=1e-12 * np.abs(tensor).max())
            # The largest eigenvalue is at least the mean of the three
            mps = f.read_cell_data("MaxPrincipalStress", i).ravel()
            assert np.all(mps >= np.trace(sigma, axis1=1, axis2=2) / 3 - 1e-9 * np.abs(mps).max())
        # The interface pressure ramps up, so the wall is stretched more at the last step
        assert 0 < np.median(f.read_cell_data("MaxPrincipalStrain", 2)) < 1e-2
        assert np.median(f.read_cell_data("MaxPrincipalStress", 2)) > np.median(
            f.read_cell_data("MaxPrincipalStress", 0)) > 0

    serial = shared_tmp_path / "cylinder_serial"
    compute_stress_strain([cylinder_run / "fsi.vtkhdf"], cylinder_run / "parameters.json", serial,
                          comm=MPI.COMM_SELF, verbose=False)
    a, b = _by_cell(output / OUTPUT_NAME, names), _by_cell(serial / OUTPUT_NAME, names)
    for name in a:
        np.testing.assert_allclose(a[name], b[name], rtol=1e-12, atol=1e-12 * np.abs(b[name]).max())


def test_material_without_cells(shared_tmp_path):
    """A material whose tag has no cells, and solid cells whose tag has no material, are refused."""
    write_run(shared_tmp_path, [{"model": "StVenantKirchhoff", "mu_s": 1.0, "lambda_s": 1.0}], [0.1], MPI.COMM_WORLD)
    extra, moved = shared_tmp_path / "parameters_extra.json", shared_tmp_path / "parameters_moved.json"
    if MPI.COMM_WORLD.rank == 0:
        prm = json.loads((shared_tmp_path / "parameters.json").read_text())
        prm["solid_materials"].append(dict(prm["solid_materials"][0], cell_tag=9))
        extra.write_text(json.dumps(prm))
        prm["solid_materials"].pop(0)
        moved.write_text(json.dumps(prm))
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ValueError, match="No cells have the cell tag 9"):
        compute_stress_strain([shared_tmp_path / "fsi.vtkhdf"], extra, shared_tmp_path / "out", verbose=False)
    with pytest.raises(ValueError, match="neither fluid nor in solid_materials"):
        compute_stress_strain([shared_tmp_path / "fsi.vtkhdf"], moved, shared_tmp_path / "out", verbose=False)
