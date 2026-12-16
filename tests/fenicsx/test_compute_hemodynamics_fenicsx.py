# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Simula Research Laboratory
import dolfinx
import numpy as np
import numpy.typing as npt
import pytest
import ufl

from vasp.postprocessing.postprocessing_fenicsx.compute_hemodynamics import (
    HemodynamicIndices,
    InterpolateDG,
    Stress,
    cauchy_stress,
    wall_shear_stress,
)


def _unit_cube_boundary(cell_type: dolfinx.mesh.CellType, N: int = 4):
    """A unit cube, its exterior facets as a submesh, and the submesh's entity map."""
    from mpi4py import MPI

    domain = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, N, N, N, cell_type=cell_type)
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


def test_stress():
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
        V_sub = dolfinx.fem.functionspace(submesh, ("DG", 1, (3,)))
        stress = Stress(u, V_sub, mu, entity_map)
        normals = _unit_cube_outward_normal(submesh)

        for A in (A0, -2.5 * A0.T):
            u.interpolate(lambda x: A @ x)
            tau = stress()
            assert tau is stress.tau

            sigma = mu * (A + A.T)
            F_exact = -normals @ sigma  # sigma is symmetric
            Ft_exact = F_exact - np.sum(F_exact * normals, axis=1)[:, None] * normals
            values = _cell_values(tau)
            np.testing.assert_allclose(
                values, np.broadcast_to(Ft_exact[:, None, :], values.shape), atol=1e-12
            )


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

        V_sub = dolfinx.fem.functionspace(submesh, ("DG", 1, (3,)))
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
