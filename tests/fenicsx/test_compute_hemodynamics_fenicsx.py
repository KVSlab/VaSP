# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Jørgen Dokken, Ottar Hellan, Simula Research Laboratory
import shutil
from pathlib import Path

import dolfinx
import numpy as np
import numpy.typing as npt
import pytest
import scifem.mesh
import ufl

from vasp.postprocessing.postprocessing_fenicsx.compute_hemodynamics import (
    HemodynamicIndices,
    InterpolateDG,
    Stress,
    cauchy_stress,
    wall_shear_stress,
)


def _unit_cube_boundary(cell_type: dolfinx.mesh.CellType, N: int = 4, partitioner=None):
    """A unit cube, its exterior facets as a submesh, and the submesh's entity map."""
    from mpi4py import MPI

    domain = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, N, N, N, cell_type=cell_type,
                                           partitioner=partitioner)
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, fdim + 1)
    facets = dolfinx.mesh.exterior_facet_indices(domain.topology)
    submesh, entity_map = dolfinx.mesh.create_submesh(domain, fdim, facets)[:2]
    return domain, submesh, entity_map


def _unit_cube_outward_normal(submesh: dolfinx.mesh.Mesh) -> npt.NDArray[np.float64]:
    """The outward unit normal of the unit cube at each local submesh cell, from its midpoint."""
    tdim = submesh.topology.dim
    num_cells = submesh.topology.index_map(tdim).size_local
    midpoints = dolfinx.mesh.compute_midpoints(
        submesh, tdim, np.arange(num_cells, dtype=np.int32)
    )
    normals = np.zeros((num_cells, 3))
    normals[np.isclose(midpoints, 0.0)] = -1.0
    normals[np.isclose(midpoints, 1.0)] = 1.0
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    return normals


def _cell_values(u: dolfinx.fem.Function) -> npt.NDArray[np.float64]:
    """Values of a blocked DG function at the dofs of each local cell, (num_cells, num_dofs, bs)."""
    V = u.function_space
    num_cells = V.mesh.topology.index_map(V.mesh.topology.dim).size_local
    bs = V.dofmap.index_map_bs
    return u.x.array.reshape(-1, bs)[V.dofmap.list[:num_cells]]


_CELL_TYPES = (dolfinx.mesh.CellType.tetrahedron, dolfinx.mesh.CellType.hexahedron)


def test_interpolate_dg_reproduces_polynomial():
    """A degree 2 volume field is reproduced exactly by DG2 on the boundary.

    Checks that each submesh cell receives the values of its own parent facet.
    """

    def f(x):
        return (x[0] ** 2, x[1] * x[2], x[0] * x[1] - x[2])

    for cell_type in _CELL_TYPES:
        domain, submesh, entity_map = _unit_cube_boundary(cell_type)
        u = dolfinx.fem.Function(dolfinx.fem.functionspace(domain, ("DG", 2, (3,))))
        u.interpolate(f)
        V_sub = dolfinx.fem.functionspace(submesh, ("DG", 2, (3,)))
        u_sub = dolfinx.fem.Function(V_sub)
        InterpolateDG(u, V_sub, entity_map)(u_sub)

        u_exact = dolfinx.fem.Function(V_sub)
        u_exact.interpolate(f)
        np.testing.assert_allclose(u_sub.x.array, u_exact.x.array, atol=1e-12)


def test_stress_with_all_cells_on_one_rank():
    """The wall shear stress is also computed where ranks have no cells: all but rank 0 here."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    for cell_type, cells_per_cube in zip(_CELL_TYPES, (6, 1)):
        num_cells = cells_per_cube if comm.rank == 0 else 0

        def all_on_rank_0(*args, **kwargs):  # the arguments depend on the dolfinx version
            # The cells of a single cube are made on rank 0
            return dolfinx.graph.adjacencylist(np.zeros((num_cells, 1), dtype=np.int32))

        domain, submesh, entity_map = _unit_cube_boundary(cell_type, 1, all_on_rank_0 if comm.size > 1 else None)
        assert domain.topology.index_map(3).size_local == num_cells
        u = dolfinx.fem.Function(dolfinx.fem.functionspace(domain, ("Lagrange", 2, (3,))))
        u.interpolate(lambda x: (x[2], 0 * x[0], 0 * x[0]))  # shear flow: |WSS| = mu on z = 0, 1 and x = 0, 1
        tau = Stress(u, dolfinx.fem.functionspace(submesh, ("DG", 0, (3,))), 3.5, entity_map)()
        normals = _unit_cube_outward_normal(submesh)
        expected = -3.5 * normals[:, [2, 1, 0]] * [1, 0, 1]
        np.testing.assert_allclose(_cell_values(tau)[:, 0], expected, atol=1e-12)


@pytest.mark.parametrize("degree", [0, 1])
def test_stress(degree):
    """The wall shear stress of a linear velocity field, which depends on the facet normal.

    With u = A x, sigma = mu (A + A^T) is constant, so on each boundary facet with outward normal
    n the tangential traction F - (F . n) n, F = -sigma n, is a constant vector. One ``Stress``
    is reused for two velocity fields, as in a time loop.
    """
    mu = 3.5
    A0 = np.array([[0.3, -1.2, 0.7], [2.0, 0.1, -0.4], [-0.8, 1.5, 0.6]])

    for cell_type in _CELL_TYPES:
        domain, submesh, entity_map = _unit_cube_boundary(cell_type)
        u = dolfinx.fem.Function(
            dolfinx.fem.functionspace(domain, ("Lagrange", 2, (3,)))
        )
        V_sub = dolfinx.fem.functionspace(submesh, ("DG", degree, (3,)))
        stress = Stress(u, V_sub, mu, entity_map)
        # The deformed-wall path with no deformation (a static geometry) must give the same
        stress_static = Stress(u, V_sub, mu, entity_map, d=dolfinx.fem.Function(u.function_space))
        normals = _unit_cube_outward_normal(submesh)

        for A in (A0, -2.5 * A0.T):
            u.interpolate(lambda x: A @ x)
            tau = stress()
            assert tau is stress.tau
            np.testing.assert_allclose(stress_static().x.array, tau.x.array, atol=1e-12)

            sigma = mu * (A + A.T)
            F_exact = -normals @ sigma  # sigma is symmetric
            Ft_exact = F_exact - np.sum(F_exact * normals, axis=1)[:, None] * normals
            values = _cell_values(tau)
            np.testing.assert_allclose(
                values, np.broadcast_to(Ft_exact[:, None, :], values.shape), atol=1e-12
            )


@pytest.mark.parametrize("degree", [0, 1])
@pytest.mark.parametrize("wall", [
    "deformed",
    pytest.param("undeformed", marks=pytest.mark.xfail(
        strict=True, reason="the WSS of the undeformed wall (#247/#248, v1.1) ignores the deformation")),
])
def test_stress_on_deformed_wall(wall, degree):
    """With an affine displacement d = B X, F = I + B is constant, and with u = A X so are the velocity gradient
    A F^-1 of the deformed configuration and the deformed normal F^-T N / |F^-T N| (Nanson) on each face of the
    unit cube. The WSS of the deformed wall is then known in closed form. The WSS of the undeformed wall, which
    uses A and N, misses it by the order of |B| (here by up to 20% of the WSS)."""
    mu = 3.5
    A = np.array([[0.3, -1.2, 0.7], [2.0, 0.1, -0.4], [-0.8, 1.5, 0.6]])
    B = np.array([[0.1, 0.05, -0.08], [0.02, -0.12, 0.06], [0.07, 0.03, 0.09]])
    F_inv = np.linalg.inv(np.eye(3) + B)
    G = A @ F_inv
    sigma = mu * (G + G.T)

    for cell_type in _CELL_TYPES:
        domain, submesh, entity_map = _unit_cube_boundary(cell_type)
        V = dolfinx.fem.functionspace(domain, ("Lagrange", 2, (3,)))
        u, d = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
        u.interpolate(lambda x: A @ x)
        d.interpolate(lambda x: B @ x)
        V_sub = dolfinx.fem.functionspace(submesh, ("DG", degree, (3,)))
        tau = Stress(u, V_sub, mu, entity_map, d=d if wall == "deformed" else None)()

        n = _unit_cube_outward_normal(submesh) @ F_inv  # rows F^-T N
        n /= np.linalg.norm(n, axis=1)[:, None]
        F = -n @ sigma  # sigma is symmetric
        expected = F - np.sum(F * n, axis=1)[:, None] * n
        values = _cell_values(tau)
        np.testing.assert_allclose(values, np.broadcast_to(expected[:, None, :], values.shape), atol=1e-12)


def test_stress_dg1_holds_linear_wall_shear_stress():
    """A quadratic velocity has a linear wall shear stress on each flat facet of the undeformed wall, which DG1
    holds exactly: at each dof it is that of the exact gradient there."""
    mu = 3.5

    def grad_u(x):
        return np.array([[0, 2 * x[1], -1], [x[2], 0, x[0]], [x[1], x[0], 0]])

    for cell_type in _CELL_TYPES:
        domain, submesh, entity_map = _unit_cube_boundary(cell_type)
        u = dolfinx.fem.Function(dolfinx.fem.functionspace(domain, ("Lagrange", 2, (3,))))
        u.interpolate(lambda x: (x[1] ** 2 - x[2], x[0] * x[2], x[0] * x[1]))
        V_sub = dolfinx.fem.functionspace(submesh, ("DG", 1, (3,)))
        tau = Stress(u, V_sub, mu, entity_map)()

        values = _cell_values(tau)
        num_cells = values.shape[0]
        points = V_sub.tabulate_dof_coordinates()[V_sub.dofmap.list[:num_cells]]
        normals = _unit_cube_outward_normal(submesh)
        expected = np.zeros_like(values)
        for c in range(num_cells):
            n = normals[c]
            for k, x in enumerate(points[c]):
                G = grad_u(x)
                F = -mu * (G + G.T) @ n
                expected[c, k] = F - (F @ n) * n
        assert np.abs(expected).max() > 1.0
        np.testing.assert_allclose(values, expected, atol=1e-12)


def test_stress_space_must_be_discontinuous_vector():
    domain, submesh, entity_map = _unit_cube_boundary(dolfinx.mesh.CellType.tetrahedron, N=1)
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(domain, ("Lagrange", 2, (3,))))
    with pytest.raises(ValueError, match="discontinuous"):
        Stress(u, dolfinx.fem.functionspace(submesh, ("Lagrange", 1, (3,))), 1.0, entity_map)
    with pytest.raises(ValueError, match="vector"):
        Stress(u, dolfinx.fem.functionspace(submesh, ("DG", 0)), 1.0, entity_map)


def test_wall_shear_stress_independent_of_pressure():
    """The wall shear stress of the full Cauchy stress equals that of ``Stress``, which omits p."""
    mu = 0.035
    for cell_type in _CELL_TYPES:
        domain, submesh, entity_map = _unit_cube_boundary(cell_type)
        u = dolfinx.fem.Function(dolfinx.fem.functionspace(domain, ("Lagrange", 2, (3,))))
        u.interpolate(lambda x: (x[1] ** 2 - x[2], x[0] * x[2], np.sin(x[0] + x[1])))
        p = dolfinx.fem.Function(dolfinx.fem.functionspace(domain, ("Lagrange", 1)))
        p.interpolate(lambda x: 10 + 50 * x[0] - 20 * x[1] * x[2])
        n = ufl.FacetNormal(domain)

        V_sub = dolfinx.fem.functionspace(submesh, ("DG", 0, (3,)))
        tau_full = dolfinx.fem.Function(V_sub)
        InterpolateDG(wall_shear_stress(cauchy_stress(u, p, mu), n), V_sub, entity_map)(
            tau_full
        )
        tau = Stress(u, V_sub, mu, entity_map)()
        assert np.abs(tau.x.array).max() > 1e-2
        np.testing.assert_allclose(tau.x.array, tau_full.x.array, atol=1e-12)


def test_hemodynamic_indices():
    """Samples ``tau_k = c_k v`` with a fixed vector ``v`` per dof give closed form indices."""
    from mpi4py import MPI

    c = np.array([1.0, 0.5, -0.25, 2.0, -1.5])
    t = np.array([0.0, 0.1, 0.3, 0.4, 0.45])

    _, submesh, _ = _unit_cube_boundary(dolfinx.mesh.CellType.tetrahedron)
    V_sub = dolfinx.fem.functionspace(submesh, ("DG", 1, (3,)))
    rng = np.random.default_rng(MPI.COMM_WORLD.rank)
    index_map = V_sub.dofmap.index_map
    num_dofs = index_map.size_local + index_map.num_ghosts
    v = rng.uniform(-1, 1, size=(num_dofs, 3)) + np.array([2, 0, 0])
    v_magnitude = np.linalg.norm(v, axis=1)

    indices = HemodynamicIndices(V_sub)
    tau = dolfinx.fem.Function(V_sub)
    for c_k, t_k in zip(c, t):
        tau.x.array[:] = (c_k * v).flatten()
        indices.add(tau, t_k)
    assert indices.num_samples == len(c)
    computed = indices.compute()

    def time_average(f):
        """Trapezoidal time average of samples ``f`` at the times ``t``."""
        return 0.5 * np.sum((f[1:] + f[:-1]) * np.diff(t)) / (t[-1] - t[0])

    mean_c = time_average(c)
    mean_c_magnitude = time_average(np.abs(c))
    osi = 0.5 * (1 - abs(mean_c) / mean_c_magnitude)
    expected = {
        "TAWSS": mean_c_magnitude * v_magnitude,
        "OSI": np.full_like(v_magnitude, osi),
        "RRT": 1 / (abs(mean_c) * v_magnitude),
        "ECAP": osi / (mean_c_magnitude * v_magnitude),
        "TWSSG": np.sum(np.abs(np.diff(c))) / (t[-1] - t[0]) * v_magnitude,
    }
    assert computed.keys() == expected.keys()
    for name, value in expected.items():
        assert computed[name].name == name
        np.testing.assert_allclose(computed[name].x.array, value, rtol=1e-12)
    assert 0 <= computed["OSI"].x.array.min() and computed["OSI"].x.array.max() <= 0.5


def test_hemodynamic_indices_zero_wall_shear_stress():
    """Indices are zero instead of dividing by zero, where there is no wall shear stress at all
    (first dofs) and where it oscillates with zero time average (remaining dofs)."""
    c = np.array([1.0, -1.0, 1.0, -1.0])
    t = np.array([0.0, 0.5, 1.5, 2.0])  # Intervals symmetric about t = 1, so <c> = 0

    _, submesh, _ = _unit_cube_boundary(dolfinx.mesh.CellType.tetrahedron)
    V_sub = dolfinx.fem.functionspace(submesh, ("DG", 1, (3,)))
    index_map = V_sub.dofmap.index_map
    num_dofs = index_map.size_local + index_map.num_ghosts
    v = np.tile([0.0, 2.0, 0.0], (num_dofs, 1))
    num_zero = num_dofs // 3
    v[:num_zero] = 0.0

    indices = HemodynamicIndices(V_sub)
    tau = dolfinx.fem.Function(V_sub)
    for c_k, t_k in zip(c, t):
        tau.x.array[:] = (c_k * v).flatten()
        indices.add(tau, t_k)
    with np.errstate(all="raise"):
        computed = indices.compute()

    tawss = 2.0  # <|c|> = 1 times |v| = 2
    expected_nonzero = {"TAWSS": tawss, "OSI": 0.5, "RRT": 0.0, "ECAP": 0.5 / tawss}
    for name, value in expected_nonzero.items():
        np.testing.assert_allclose(computed[name].x.array[:num_zero], 0.0, atol=1e-14)
        np.testing.assert_allclose(computed[name].x.array[num_zero:], value, rtol=1e-12)
    np.testing.assert_allclose(computed["TWSSG"].x.array[:num_zero], 0.0, atol=1e-14)


def test_stress_on_interior_facets():
    """On the interior facets x = 1/2 of a unit cube, the wall shear stress of either side, with that side's
    gradient and outward normal. u = A x on the left and A x + (x_0 - 1/2) c on the right."""
    from mpi4py import MPI

    mu = 2.0
    A = np.array([[0.3, -1.2, 0.7], [2.0, 0.1, -0.4], [-0.8, 1.5, 0.6]])
    c = np.array([0.5, -2.0, 1.0])
    domain = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 4, 4, 4)
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    num_owned = domain.topology.index_map(tdim - 1).size_local
    facets = dolfinx.mesh.locate_entities(domain, tdim - 1, lambda x: np.isclose(x[0], 0.5))
    submesh, entity_map = dolfinx.mesh.create_submesh(domain, tdim - 1, facets[facets < num_owned])[:2]
    num_cells = domain.topology.index_map(tdim).size_local + domain.topology.index_map(tdim).num_ghosts
    midpoints = dolfinx.mesh.compute_midpoints(domain, tdim, np.arange(num_cells, dtype=np.int32))
    left = np.flatnonzero(midpoints[:, 0] < 0.5).astype(np.int32)
    right = np.flatnonzero(midpoints[:, 0] > 0.5).astype(np.int32)

    u = dolfinx.fem.Function(dolfinx.fem.functionspace(domain, ("Lagrange", 2, (3,))))
    u.interpolate(lambda x: A @ x + np.maximum(x[0] - 0.5, 0.0) * c[:, None])
    V_sub = dolfinx.fem.functionspace(submesh, ("DG", 0, (3,)))
    e0 = np.array([1.0, 0, 0])
    for cells, grad, n in ((left, A, e0), (right, A + np.outer(c, e0), -e0)):
        tau = Stress(u, V_sub, mu, entity_map, cells)()
        F = -mu * (grad + grad.T) @ n
        expected = F - (F @ n) * n
        np.testing.assert_allclose(tau.x.array.reshape(-1, 3), np.broadcast_to(expected, (len(tau.x.array) // 3, 3)),
                                   atol=1e-12)
    with pytest.raises(ValueError, match="both cells"):
        Stress(u, V_sub, mu, entity_map)


def write_poiseuille_run(source: Path, folder: Path, amplitudes, times, R: float, U: float,
                         B: npt.NDArray[np.float64] | None = None) -> None:
    """A run folder on the mesh of ``source`` with Poiseuille flow along y, v = c U (1 - r^2 / R^2) with c from
    ``amplitudes`` at ``times``, in the fluid cells, and with ``B`` the displacement d = B X at every step."""
    import io4dolfinx
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    mesh = io4dolfinx.read_mesh(source, comm, backend="vtkhdf", time=0.001)
    cell_tags = io4dolfinx.read_meshtags(source, mesh, "domains", backend="vtkhdf")
    facet_tags = io4dolfinx.read_meshtags(source, mesh, "boundaries", backend="vtkhdf")
    path = folder / "fsi.vtkhdf"
    if comm.rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(source.parent / "parameters.json", folder)
    comm.barrier()
    io4dolfinx.write_mesh(path, mesh, time=times[0], backend="vtkhdf")
    io4dolfinx.write_meshtags(path, mesh, cell_tags, meshtag_name="domains", backend="vtkhdf")
    io4dolfinx.write_meshtags(path, mesh, facet_tags, meshtag_name="boundaries", backend="vtkhdf")
    v = dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh, 3), name="velocity")
    x = mesh.geometry.x
    profile = np.zeros_like(x)
    profile[:, 1] = U * (1 - (x[:, 0] ** 2 + x[:, 2] ** 2) / R**2)
    d = dolfinx.fem.Function(v.function_space, name="displacement")
    if B is not None:
        d.x.array[:] = (x @ B.T).ravel()
    for c, t in zip(amplitudes, times):
        v.x.array[:] = (c * profile).ravel()
        for f in (v, d) if B is not None else (v,):
            io4dolfinx.write_point_data(path, f, time=t, mode=io4dolfinx.FileMode.append, backend_args=None,
                                        backend="vtkhdf")


def read_wall_values(path: Path, name: str, step: int = 0):
    """Cell data ``name`` of a wall output file, and the corners of each (straight) triangle."""
    from vasp.postprocessing.vtkhdf import VTKHDFFile

    with VTKHDFFile(path) as f:
        offsets, connectivity, _ = f.cells()
        return f.read_cell_data(name, step), f.points()[connectivity[offsets[:-1, None] + np.arange(3)]]


@pytest.mark.parametrize("displacement", ["zero", "affine"])
def test_compute_hemodynamics_poiseuille(cylinder_run, shared_tmp_path, displacement):
    """Poiseuille flow along y in the cylinder. P2 holds it exactly, so the WSS of each wall triangle is that of
    the exact gradient at its midpoint with its normal, and about 2 mu U / R in the flow direction. With the
    amplitude reversing in time, OSI is the same closed form everywhere. A zero displacement gives the WSS of the
    undeformed wall. An affine displacement d = B X keeps the wall triangles flat and the WSS linear on them, so
    the midpoint value is exact with grad(v) F^-1 and the normal F^-T N/|F^-T N|. The WSS file holds the
    displacement of the wall at each step."""
    from mpi4py import MPI

    from vasp.postprocessing.postprocessing_fenicsx.compute_hemodynamics import main

    R, U, mu = 0.5e-3, 0.2, 3.5e-3
    amplitudes, times = np.array([1.0, 0.5, -0.25]), np.array([0.001, 0.002, 0.004])
    B = {"zero": np.zeros((3, 3)),
         "affine": np.array([[0.1, 0.05, -0.08], [0.02, -0.12, 0.06], [0.07, 0.03, 0.09]])}[displacement]
    F_inv = np.linalg.inv(np.eye(3) + B)
    folder = shared_tmp_path / f"poiseuille_{displacement}"
    write_poiseuille_run(cylinder_run / "fsi.vtkhdf", folder, amplitudes, times, R, U, B)
    main(["--folder", str(folder)])

    if MPI.COMM_WORLD.rank == 0:
        output = folder / "postprocessing"
        wss, corners = read_wall_values(output / "wss.vtkhdf", "WSS")
        assert len(corners) == 173  # the facets tagged fsi
        midpoint = corners.mean(axis=1)
        n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        n *= np.sign(n[:, 0] * midpoint[:, 0] + n[:, 2] * midpoint[:, 2])[:, None]  # out of the fluid
        n = n @ F_inv  # F^-T N, the deformed normal
        n /= np.linalg.norm(n, axis=1)[:, None]
        g = -2 * U / R**2 * midpoint * [1, 0, 1]  # grad v = e_y g^T, on the undeformed mesh
        grad_v = np.einsum("i,kj->kij", [0.0, 1.0, 0.0], g) @ F_inv
        F = -mu * np.einsum("kij,kj->ki", grad_v + grad_v.transpose(0, 2, 1), n)
        expected = F - np.sum(F * n, axis=1)[:, None] * n
        np.testing.assert_allclose(wss, expected, atol=1e-10 * mu * U / R)
        if not B.any():
            area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                                        axis=1)
            mean_wss = np.sum(wss * area[:, None], axis=0) / area.sum()
            np.testing.assert_allclose(mean_wss, [0, 2 * mu * U / R, 0], rtol=0.05, atol=0.002 * mu * U / R)

        from vasp.postprocessing.vtkhdf import VTKHDFFile

        with VTKHDFFile(output / "wss.vtkhdf") as f:
            for step in range(len(times)):
                np.testing.assert_allclose(f.read_point_data("displacement", step), f.points() @ B.T, atol=1e-14)
        with VTKHDFFile(output / "hemodynamic_indices.vtkhdf") as f:
            assert f.point_data_names == []

        tawss, _ = read_wall_values(output / "hemodynamic_indices.vtkhdf", "TAWSS")
        osi, _ = read_wall_values(output / "hemodynamic_indices.vtkhdf", "OSI")
        c, dt = amplitudes, np.diff(times)
        mean_c, mean_abs_c = [0.5 * np.sum((f[1:] + f[:-1]) * dt) / (times[-1] - times[0]) for f in (c, abs(c))]
        np.testing.assert_allclose(tawss[:, 0], mean_abs_c * np.linalg.norm(expected, axis=1), rtol=1e-10)
        np.testing.assert_allclose(osi, 0.5 * (1 - abs(mean_c) / mean_abs_c), rtol=1e-10)


def test_compute_hemodynamics_requires_displacement(cylinder_run, shared_tmp_path):
    """A run without displacement is refused: the run-folder format requires it."""
    from vasp.postprocessing.postprocessing_fenicsx.compute_hemodynamics import main

    folder = shared_tmp_path / "poiseuille_no_displacement"
    write_poiseuille_run(cylinder_run / "fsi.vtkhdf", folder, [1.0, 0.5], [0.001, 0.002], 0.5e-3, 0.2)
    with pytest.raises(ValueError, match="No displacement in .*fsi.vtkhdf"):
        main(["--folder", str(folder)])


def test_compute_hemodynamics_no_wss(cylinder_run, shared_tmp_path):
    """With --no-wss there is no wss.vtkhdf, not even a stale one from an earlier run, and the indices are stamped
    with the time of the last selected step."""
    from mpi4py import MPI

    from vasp.postprocessing.postprocessing_fenicsx.compute_hemodynamics import main
    from vasp.postprocessing.vtkhdf import VTKHDFFile

    comm = MPI.COMM_WORLD
    folder = shared_tmp_path / "poiseuille_no_wss"
    times = [0.001, 0.002, 0.004]
    write_poiseuille_run(cylinder_run / "fsi.vtkhdf", folder, [1.0, 0.5, -0.25], times, 0.5e-3, 0.2, np.zeros((3, 3)))
    output = folder / "postprocessing"
    if comm.rank == 0:
        output.mkdir()
        (output / "wss.vtkhdf").write_text("from an earlier run")
    comm.barrier()
    main(["--folder", str(folder), "--no-wss", "--end-time", str(times[1])])
    comm.barrier()
    assert not (output / "wss.vtkhdf").exists()
    with VTKHDFFile(output / "hemodynamic_indices.vtkhdf") as f:
        np.testing.assert_array_equal(f.times, [times[1]])
