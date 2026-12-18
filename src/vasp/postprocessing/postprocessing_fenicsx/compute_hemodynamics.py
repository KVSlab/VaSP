# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Jørgen Dokken, Ottar Hellan, Simula Research Laboratory
"""Wall shear stress and hemodynamic indices in dolfinx."""
import dolfinx
import numpy as np
import numpy.typing as npt
from scifem.interpolation import SurfaceSubmeshInterpolation
from fenicsx_compat.mesh import submesh_to_parent
import ufl


def _cpp_topology(topology):
    """The C++ topology of a topology, given as the Python wrapper or as the C++ object.

    dolfinx 0.11 has no ``__eq__`` on the Python ``Topology`` wrapper, so two wrappers of one
    topology compare unequal there; comparing the C++ objects works on every version.
    """
    return getattr(topology, "_cpp_object", topology)


class InterpolateDG:
    """Interpolate an expression on a mesh into a space on a facet submesh of its exterior boundary.

    Each submesh cell takes the expression from the cell of its parent facet. The submesh must
    hold every exterior facet of the mesh, as from :py:func:`dolfinx.mesh.exterior_facet_indices`.
    """

    def __init__(
        self,
        expr: ufl.core.expr.Expr,
        V_sub: dolfinx.fem.FunctionSpace,
        entity_map: dolfinx.mesh.EntityMap,
    ):
        assert _cpp_topology(V_sub.mesh.topology) == _cpp_topology(entity_map.sub_topology)
        parent_facets = submesh_to_parent(entity_map)
        exterior_facet_indices = dolfinx.mesh.exterior_facet_indices(
            entity_map.topology
        )
        sub_facets = np.arange(len(parent_facets), dtype=np.int32)
        assert np.isin(parent_facets, exterior_facet_indices).all()
        assert len(parent_facets) == len(exterior_facet_indices)
        domains = ufl.domain.extract_domains(expr)
        assert len(domains) == 1, "Expression must be defined on a single domain"
        domain = domains[0].ufl_cargo()  # type: ignore[attr-defined]

        assert _cpp_topology(domain.topology) == _cpp_topology(entity_map.topology)

        # One (cell, local facet) pair per submesh cell, in the order of the submesh cells
        interpolation_entities = dolfinx.fem.compute_integration_domains(
            dolfinx.fem.IntegralType.exterior_facet,
            dolfinx.mesh.Topology(_cpp_topology(domain.topology)),
            parent_facets,
        ).reshape(-1, 2)
        self._interpolator = SurfaceSubmeshInterpolation(
            expr, V_sub, sub_facets, interpolation_entities
        )

    def __call__(self, u_surface: dolfinx.fem.Function):
        self._interpolator.apply(u_surface)


def cauchy_stress(
    u: ufl.core.expr.Expr,
    p: ufl.core.expr.Expr | float,
    mu_f: ufl.core.expr.Expr | float,
) -> ufl.core.expr.Expr:
    """The Cauchy stress ``sigma = 2 mu_f sym(grad(u)) - p I`` of a Newtonian fluid."""
    return 2 * mu_f * ufl.sym(ufl.grad(u)) - p * ufl.Identity(u.ufl_shape[0])


def wall_shear_stress(sigma: ufl.core.expr.Expr, n: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    """The wall shear stress of a stress tensor on a fluid boundary with outward unit normal ``n``.

    The fluid exerts the traction ``F = -sigma n`` on the wall, and the wall shear stress is its
    tangential part ``(I - n n^T) F = F - (F . n) n``. An isotropic part ``-p I`` of ``sigma``
    gives ``F = p n``, which has no tangential part, so the pressure does not contribute and
    ``sigma`` may be passed with or without it.
    """
    F = -sigma * n
    return F - ufl.inner(F, n) * n


class Stress:
    """Wall shear stress of a velocity field, on a facet submesh of its mesh.

    See :py:func:`wall_shear_stress`. Since the pressure does not contribute, only the viscous
    part ``2 mu_f sym(grad(u))`` of the Cauchy stress is used. The expression is compiled once,
    and every call evaluates it at the current values of ``u`` directly at the interpolation
    points of ``V_sub``, without a projection.

    Args:
        u: Velocity field on the parent mesh
        V_sub: Vector space on the facet submesh to evaluate the wall shear stress in
        mu_f: Dynamic viscosity
        entity_map: Entity map from :py:func:`dolfinx.mesh.create_submesh` relating the submesh
            of ``V_sub`` to the mesh of ``u``
    """

    def __init__(
        self,
        u: dolfinx.fem.Function,
        V_sub: dolfinx.fem.FunctionSpace,
        mu_f: float | dolfinx.fem.Constant,
        entity_map: dolfinx.mesh.EntityMap,
    ):
        n = ufl.FacetNormal(u.function_space.mesh)
        sigma_viscous = cauchy_stress(u, 0.0, mu_f)
        self._interpolator = InterpolateDG(
            wall_shear_stress(sigma_viscous, n), V_sub, entity_map
        )
        self._tau = dolfinx.fem.Function(V_sub, name="WSS")

    @property
    def tau(self) -> dolfinx.fem.Function:
        """The wall shear stress from the last call."""
        return self._tau

    def __call__(self) -> dolfinx.fem.Function:
        """Compute the wall shear stress at the current values of the velocity field."""
        self._interpolator(self._tau)
        return self._tau


class HemodynamicIndices:
    """Time-averaged hemodynamic indices from a sequence of wall shear stress samples.

    With ``<f> = 1 / T int_{t_0}^{t_N} f dt`` the time average over ``T = t_N - t_0``, the indices
    are (see https://kvslab.github.io/VaMPy/quantities.html)

    - ``TAWSS = <|tau|>``
    - ``OSI = (1 - |<tau>| / TAWSS) / 2``
    - ``RRT = 1 / |<tau>|``, which equals ``1 / ((1 - 2 OSI) TAWSS)``
    - ``ECAP = OSI / TAWSS``
    - ``TWSSG = <|d tau / dt|>``

    The time steps between samples may vary. ``<tau>`` and ``<|tau|>`` use the trapezoidal rule,
    and ``tau`` is taken as linear in time between samples for ``TWSSG``, which then is
    ``sum_k |tau_k - tau_{k-1}| / T``. Where the denominator of OSI, RRT or ECAP is zero (no
    wall shear stress, or none on average), that index is set to zero.

    The indices are computed dof by dof, in a scalar space with the same element and dofmap as
    each component of the wall shear stress space. For a Lagrange space, this is the
    interpolation of each (nonlinear) index into it, since its dofs are point evaluations.

    Args:
        V: Vector space of the wall shear stress samples
    """

    def __init__(self, V: dolfinx.fem.FunctionSpace):
        self._V = V
        self._bs = V.dofmap.index_map_bs
        element = V.ufl_element()
        assert len(V.value_shape) == 1, "The wall shear stress space must be vector valued"
        self._Q = dolfinx.fem.functionspace(V.mesh, element.sub_elements[0])
        assert np.array_equal(self._Q.dofmap.list, V.dofmap.list)

        num_dofs = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
        dtype = V.mesh.geometry.x.dtype
        # Time integrals over [t_0, t_prev] of tau, |tau| and |d tau / dt|
        self._int_tau = np.zeros((num_dofs, self._bs), dtype=dtype)
        self._int_tau_magnitude = np.zeros(num_dofs, dtype=dtype)
        self._int_twssg = np.zeros(num_dofs, dtype=dtype)
        self._tau_prev = np.zeros_like(self._int_tau)
        self._tau_magnitude_prev = np.zeros_like(self._int_tau_magnitude)
        self._t_first: float | None = None
        self._t_prev: float | None = None
        self._num_samples = 0

    @property
    def num_samples(self) -> int:
        """The number of wall shear stress samples added."""
        return self._num_samples

    def add(self, tau: dolfinx.fem.Function, t: float):
        """Add the wall shear stress sample ``tau`` at time ``t``.

        Args:
            tau: Wall shear stress in the space the indices were created with
            t: Time of the sample, larger than that of the previous sample
        """
        assert tau.function_space == self._V
        tau_k = tau.x.array.reshape(-1, self._bs)
        tau_magnitude_k = np.linalg.norm(tau_k, axis=1)
        if self._t_prev is None:
            self._t_first = t
        else:
            dt = t - self._t_prev
            assert dt > 0, "Samples must be added in increasing time"
            self._int_tau += 0.5 * dt * (self._tau_prev + tau_k)
            self._int_tau_magnitude += 0.5 * dt * (self._tau_magnitude_prev + tau_magnitude_k)
            # |d tau / dt| = |tau_k - tau_{k-1}| / dt on the interval, integrated over dt
            self._int_twssg += np.linalg.norm(tau_k - self._tau_prev, axis=1)
        self._tau_prev[:] = tau_k
        self._tau_magnitude_prev[:] = tau_magnitude_k
        self._t_prev = t
        self._num_samples += 1

    def compute(self) -> dict[str, dolfinx.fem.Function]:
        """The indices from the samples added so far, keyed and named by their abbreviation."""
        assert self._num_samples >= 2, "At least two samples are needed"
        assert self._t_first is not None and self._t_prev is not None
        T = self._t_prev - self._t_first
        tawss = self._int_tau_magnitude / T
        mean_tau_magnitude = np.linalg.norm(self._int_tau / T, axis=1)

        def divide(a: npt.NDArray[np.floating], b: npt.NDArray[np.floating]):
            """``a / b``, and zero where ``b`` is zero."""
            return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

        osi = 0.5 * (1 - divide(mean_tau_magnitude, tawss))
        osi[tawss == 0] = 0.0
        values = {
            "TAWSS": tawss,
            "OSI": osi,
            "RRT": divide(np.ones_like(mean_tau_magnitude), mean_tau_magnitude),
            "ECAP": divide(osi, tawss),
            "TWSSG": self._int_twssg / T,
        }
        indices = {}
        for name, value in values.items():
            indices[name] = dolfinx.fem.Function(self._Q, name=name)
            indices[name].x.array[:] = value
        return indices
