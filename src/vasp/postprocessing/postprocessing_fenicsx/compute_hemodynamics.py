# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Jørgen Dokken, Ottar Hellan, Simula Research Laboratory
"""Wall shear stress and hemodynamic indices in dolfinx."""
import argparse
import time
from typing import Sequence

import dolfinx
import io4dolfinx
import numpy as np
import numpy.typing as npt
from scifem.interpolation import SurfaceSubmeshInterpolation
from fenicsx_compat.mesh import submesh_to_parent
import ufl
from mpi4py import MPI

from vasp.postprocessing.fsi_run import (
    RunPaths,
    add_run_arguments,
    add_time_arguments,
    read_parameters,
    resolve_run_paths,
)
from vasp.postprocessing.postprocessing_fenicsx.fsi_output import FSIOutput


def facet_integration_entities(
    mesh: dolfinx.mesh.Mesh,
    facets: npt.NDArray[np.int32],
    cells: npt.NDArray[np.int32] | None = None,
) -> npt.NDArray[np.int32]:
    """The (cell, local facet) pair of each facet, shape (len(facets), 2).

    The cell is the facet's only cell, or with ``cells`` given, its cell among ``cells``, which is needed
    for interior facets such as a fluid-solid interface.
    """
    topology = mesh.topology
    tdim = topology.dim
    topology.create_connectivity(tdim - 1, tdim)
    topology.create_connectivity(tdim, tdim - 1)
    f2c = topology.connectivity(tdim - 1, tdim)
    c2f = topology.connectivity(tdim, tdim - 1)
    cell_map = topology.index_map(tdim)
    allowed = np.ones(cell_map.size_local + cell_map.num_ghosts, dtype=bool)
    if cells is not None:
        allowed[:] = False
        allowed[cells] = True

    facets = np.asarray(facets, dtype=np.int32)
    first = f2c.offsets[facets]
    num_cells = f2c.offsets[facets + 1] - first
    c0 = f2c.array[first]
    c1 = np.where(num_cells == 2, f2c.array[np.minimum(first + 1, len(f2c.array) - 1)], -1)
    in0, in1 = allowed[c0], (c1 >= 0) & allowed[np.maximum(c1, 0)]
    if np.any(in0 & in1):
        raise ValueError("Facets with both cells allowed: pass the cells of one side")
    if np.any(~in0 & ~in1):
        raise ValueError("Facets with no allowed cell")
    cell = np.where(in0, c0, c1).astype(np.int32)

    # From the cell type, since a rank may have no cells to count the facets of
    facets_per_cell = mesh.ufl_cell().num_facets
    cell_facets = c2f.array.reshape(-1, facets_per_cell)[cell]
    local = np.argmax(cell_facets == facets[:, None], axis=1).astype(np.int32)
    return np.column_stack([cell, local])


def _cpp_topology(topology):
    """The C++ topology of a topology, given as the Python wrapper or as the C++ object.

    dolfinx 0.11 has no ``__eq__`` on the Python ``Topology`` wrapper, so two wrappers of one
    topology compare unequal there; comparing the C++ objects works on every version.
    """
    return getattr(topology, "_cpp_object", topology)


class InterpolateDG:
    """Interpolate an expression on a mesh into a space on a facet submesh of it.

    Each submesh cell takes the expression from one cell of its parent facet: see
    :py:func:`facet_integration_entities` for ``cells``.
    """

    def __init__(
        self,
        expr: ufl.core.expr.Expr,
        V_sub: dolfinx.fem.FunctionSpace,
        entity_map: dolfinx.mesh.EntityMap,
        cells: npt.NDArray[np.int32] | None = None,
    ):
        assert _cpp_topology(V_sub.mesh.topology) == _cpp_topology(entity_map.sub_topology)
        parent_facets = submesh_to_parent(entity_map)
        sub_facets = np.arange(len(parent_facets), dtype=np.int32)
        domains = ufl.domain.extract_domains(expr)
        assert len(domains) == 1, "Expression must be defined on a single domain"
        assert isinstance(domains[0], ufl.Mesh)
        domain = domains[0].ufl_cargo()

        assert _cpp_topology(domain.topology) == _cpp_topology(entity_map.topology)
        interpolation_entities = facet_integration_entities(
            dolfinx.mesh.Mesh(domain, domains[0]), parent_facets, cells
        )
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
    """Wall shear stress of a velocity field, in a discontinuous vector space on a facet submesh of its mesh.

    See :py:func:`wall_shear_stress`. Since the pressure does not contribute, only the viscous
    part of the Cauchy stress is used. With a displacement ``d`` of the mesh (the ALE displacement
    of an FSI run), the stress and the normal are those of the deformed wall: with ``F = I + grad(d)``,
    the velocity gradient is ``grad(u) F^-1`` and the normal is ``F^-T N / |F^-T N|`` (Nanson's
    formula), where ``N`` is the normal of the undeformed facet. Without ``d``, the undeformed wall
    is used. The expression is compiled once, and every call evaluates it at the current values of
    ``u`` and ``d`` at the interpolation points of ``V_sub`` on each facet, without a projection.

    The space must be discontinuous, since the wall shear stress jumps between facets: a dof shared
    by two facets would get the value of either. In DG0, the value is that at the facet midpoint,
    which is the facet average where the wall shear stress is linear on the facet: for P2 velocity
    on the undeformed, straight-sided wall, which DG1 then holds exactly. On the deformed wall,
    ``F^-1`` makes it nonlinear, and the midpoint value approximates the average.

    Args:
        u: Velocity field on the parent mesh
        V_sub: Discontinuous vector space on the facet submesh to evaluate the wall shear stress in
        mu_f: Dynamic viscosity
        entity_map: Entity map from :py:func:`dolfinx.mesh.create_submesh` relating the submesh
            of ``V_sub`` to the mesh of ``u``
        cells: The fluid cells, needed where the submesh facets are interior facets of the mesh of ``u``
        d: Displacement of the mesh of ``u``, for the wall shear stress on the deformed wall
    """

    def __init__(
        self,
        u: dolfinx.fem.Function,
        V_sub: dolfinx.fem.FunctionSpace,
        mu_f: float | dolfinx.fem.Constant,
        entity_map: dolfinx.mesh.EntityMap,
        cells: npt.NDArray[np.int32] | None = None,
        d: dolfinx.fem.Function | None = None,
    ):
        if len(V_sub.value_shape) != 1:
            raise ValueError("The wall shear stress must be evaluated in a vector space")
        # Dofs on the closure of a facet of a submesh cell are shared with its neighbour
        if len(V_sub.dofmap.dof_layout.entity_closure_dofs(V_sub.mesh.topology.dim - 1, 0)) > 0:
            raise ValueError("The wall shear stress must be evaluated in a discontinuous space")
        N = ufl.FacetNormal(u.function_space.mesh)
        if d is None:
            grad_u, n = ufl.grad(u), N
        else:
            F_inv = ufl.inv(ufl.Identity(len(u)) + ufl.grad(d))
            grad_u = ufl.grad(u) * F_inv
            n = F_inv.T * N / ufl.sqrt(ufl.inner(F_inv.T * N, F_inv.T * N))
        sigma_viscous = mu_f * (grad_u + grad_u.T)
        self._interpolator = InterpolateDG(
            wall_shear_stress(sigma_viscous, n), V_sub, entity_map, cells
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


def wall_submesh(
    mesh: dolfinx.mesh.Mesh, facet_tags: dolfinx.mesh.MeshTags, wall_tags: Sequence[int]
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.EntityMap, npt.NDArray[np.int32]]:
    """The owned facets tagged with any of ``wall_tags``, as a submesh, with its entity map and the parent
    geometry node of each of its nodes."""
    fdim = mesh.topology.dim - 1
    facets = np.unique(np.hstack([facet_tags.find(tag) for tag in wall_tags])).astype(np.int32)
    facets = facets[facets < mesh.topology.index_map(fdim).size_local]
    submesh, entity_map, _, nodes = dolfinx.mesh.create_submesh(mesh, fdim, facets)
    return submesh, entity_map, nodes


def compute_hemodynamics(
    paths: RunPaths,
    start: float | None = None,
    end: float | None = None,
    stride: int = 1,
    save_wss: bool = True,
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> dict[str, float]:
    """Write the WSS of each selected step and the hemodynamic indices over them, on the fluid-solid interface
    (facet tag ``fsi``, a tag or a list). The WSS is that of the deformed wall, from the velocity and the
    displacement. ``wss.vtkhdf`` also holds the displacement of the wall, to warp it by in ParaView; with
    ``save_wss=False`` it is not written, and one from an earlier run is removed. The indices are written at the
    time of the last selected step. Returns timings [s]."""
    timings = {"setup": -time.perf_counter()}
    prm = read_parameters(paths.parameters)
    run = FSIOutput(paths.inputs, comm)
    missing = [str(f.path) for f in run.files if "displacement" not in f.point_data_names]
    if missing:
        raise ValueError(f"No displacement in {', '.join(missing)}")
    steps = run.select_steps(start, end, stride)
    if len(steps) < 2:
        raise ValueError(f"{len(steps)} steps selected: at least two are needed")
    wall_tags = [int(tag) for tag in np.atleast_1d(prm.facet_tags["fsi"])]
    wall, entity_map, wall_nodes = wall_submesh(run.mesh, run.facet_tags, wall_tags)

    v = dolfinx.fem.Function(run.function_space(3), name="velocity")
    d = dolfinx.fem.Function(run.function_space(3), name="displacement")
    d_wall = dolfinx.fem.Function(run.function_space(3, wall), name="displacement")
    V_wss = dolfinx.fem.functionspace(wall, ("DG", 0, (3,)))
    stress = Stress(v, V_wss, prm.mu_f, entity_map, cells=run.cell_tags.find(prm.fluid_tag), d=d)
    indices = HemodynamicIndices(V_wss)

    if comm.rank == 0:
        paths.output.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    wss_path = paths.output / "wss.vtkhdf"
    if save_wss:
        io4dolfinx.write_mesh(wss_path, wall, time=steps[0].time, backend="vtkhdf")
    elif comm.rank == 0 and wss_path.exists():
        # A stale file would look like the output of this run
        wss_path.unlink()
        print(f"Removed {wss_path} of an earlier run", flush=True)
    timings["setup"] += time.perf_counter()

    timings.update(read=0.0, wss=0.0, write=0.0)
    for k, step in enumerate(steps):
        t0 = time.perf_counter()
        run.read("velocity", step, v)
        run.read("displacement", step, d)
        t1 = time.perf_counter()
        tau = stress()
        indices.add(tau, step.time)
        t2 = time.perf_counter()
        if save_wss:
            io4dolfinx.write_cell_data(wss_path, tau, time=step.time, mode=io4dolfinx.FileMode.append,
                                       backend_args=None, backend="vtkhdf")
            d_wall.x.array[:] = d.x.array.reshape(-1, 3)[wall_nodes].ravel()
            io4dolfinx.write_point_data(wss_path, d_wall, time=step.time, mode=io4dolfinx.FileMode.append,
                                        backend_args=None, backend="vtkhdf")
        t3 = time.perf_counter()
        timings["read"] += t1 - t0
        timings["wss"] += t2 - t1
        timings["write"] += t3 - t2
        if comm.rank == 0 and (k % 50 == 0 or k == len(steps) - 1):
            print(f"Step {k + 1}/{len(steps)}, t = {step.time:.6g}", flush=True)

    t0 = time.perf_counter()
    indices_path = paths.output / "hemodynamic_indices.vtkhdf"
    io4dolfinx.write_mesh(indices_path, wall, time=steps[-1].time, backend="vtkhdf")
    for f in indices.compute().values():
        io4dolfinx.write_cell_data(indices_path, f, time=steps[-1].time, mode=io4dolfinx.FileMode.append,
                                   backend_args=None, backend="vtkhdf")
    timings["indices"] = time.perf_counter() - t0
    run.close()
    return timings


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Wall shear stress and hemodynamic indices (TAWSS, OSI, RRT, "
                                                 "ECAP, TWSSG) on the fluid-solid interface.")
    add_run_arguments(parser)
    add_time_arguments(parser)
    parser.add_argument("--no-wss", action="store_true",
                        help="don't write wss.vtkhdf (the WSS and wall displacement of each step), and remove one "
                             "from an earlier run")
    args = parser.parse_args(argv)
    comm = MPI.COMM_WORLD
    timings = compute_hemodynamics(resolve_run_paths(args), args.start_time, args.end_time, args.stride,
                                   save_wss=not args.no_wss, comm=comm)
    timings = {key: comm.allreduce(value, op=MPI.MAX) for key, value in timings.items()}
    if comm.rank == 0:
        print("Time [s]: " + ", ".join(f"{key} {value:.2f}" for key, value in timings.items()))


if __name__ == "__main__":
    main()
