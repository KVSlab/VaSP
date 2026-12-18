# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""
FEniCSx placeholder FSI solver for tests: the tiny cylinder problem of ``cylinder.py``.

This is not a replacement for turtleFSI. It runs only the cylinder case that the post-processing tests use, so
that FEniCSx tests can make their own simulation output. The formulation is turtleFSI's monolithic ALE
formulation with Laplace mesh motion and a St. Venant-Kirchhoff solid, with every parameter of the problem, boundary
condition and the Newton stopping rule as in ``cylinder.py`` and turtleFSI. It is adapted from ``fsi2_harmonic.py``
and ``fsi2_biharmonic_simple.py`` in fenicsx_fsi_solver (https://github.com/ottarph/fenicsx_fsi_solver, MIT), by
the same author. It differs from turtleFSI in two ways: the pressure lives on a fluid submesh, not on the whole
mesh with its solid rows replaced by identity rows, and the output is always P2 at the nodes of a degree-2 mesh
(see below), where ``cylinder.py`` writes P1 (``save_deg=1``).

With both solvers converged to a residual of 1e-16, the displacement, velocity and pressure agree with turtleFSI's
to 1e-12 relative to each field's largest value, at the mesh vertices of ``tests/test_data/cylinder/cylinder.h5``
(``T=0.002, theta=0.51``, serial; the largest difference, 9e-13, is in the displacement of the first step). With
the default tolerances they differ by a relative 1e-5 to 1e-3, because their Newton iterations differ. turtleFSI
assembles its Jacobian with quadrature degree 4 (its default; ``cylinder.py`` sets 6, which reaches only the
residual) and reuses it for 20 steps. Its first update of the pressure is also larger: its L2 norm, which the
stopping rule tests, is 6.0e-6 in the first step against 7.6e-7 here, so turtleFSI takes one more Newton update
in that step.

Output, in ``folder``:

- ``fsi.vtkhdf``: the mesh with a degree-2 coordinate element, written by io4dolfinx, with the cell tags
  ``domains`` and the facet tags ``boundaries`` of the input mesh (facets marked 0 left out). At every
  ``save_step``-th step (as turtleFSI, none at t = 0), the point data ``displacement`` and ``velocity`` (P2) and
  ``pressure`` (P1 on the fluid, 0 on the solid), all at the geometry nodes.
- ``parameters.json``: what postprocessing needs that ``fsi.vtkhdf`` doesn't hold; see :py:func:`run_parameters`.

Run in parallel with, e.g.::

    mpirun -n 2 python -m vasp.simulations_fenicsx.cylinder \
        --mesh-path tests/test_data/cylinder/cylinder.h5 --folder results -T 0.002 --dt 0.001 --theta 0.51
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import h5py
import io4dolfinx
import numpy as np
import numpy.typing as npt
import scifem
import scifem.mesh
import ufl
from fenicsx_compat.mesh import reconstruct_mesh
from mpi4py import MPI
from petsc4py import PETSc


def cylinder_parameters() -> dict[str, Any]:
    """The parameters of ``cylinder.py`` (``set_problem_parameters``) and the turtleFSI defaults it relies on."""
    E_s = 1e6  # Young's modulus of the solid [Pa]
    nu_s = 0.45  # Poisson ratio of the solid
    mu_s = E_s / (2 * (1 + nu_s))
    lambda_s = nu_s * 2.0 * mu_s / (1.0 - 2.0 * nu_s)
    return dict(
        T=0.1,  # end time [s]; as in turtleFSI, the last step is at T + dt
        dt=0.001,  # time step [s]
        theta=0.501,  # theta scheme parameter
        save_step=1,  # write every save_step-th step
        atol=1e-6,  # Newton: stop when the residual norm before an update is below atol ...
        rtol=1e-6,  # ... or when the L2 norm of the update is below rtol
        max_it=50,  # maximum number of Newton iterations
        quadrature_degree=6,
        d_deg=2,
        v_deg=2,
        p_deg=1,
        inlet_id=2,  # inlet of the fluid
        outlet_ids=[3],  # outlets of the fluid
        inlet_outlet_s_id=11,  # inlet and outlet of the solid
        fsi_id=22,  # fluid-solid interface
        rigid_id=11,  # "rigid wall" for the fluid and the mesh problem
        outer_wall_id=33,  # outer surface of the solid
        rho_f=1.025e3,  # fluid density [kg/m^3]
        mu_f=3.5e-3,  # fluid dynamic viscosity [Pa s]
        dx_f_id=1,  # fluid cells
        v_max_final=0.75,  # centreline velocity of the parabolic inflow after the ramp [m/s]
        P_final=10000,  # pressure on the solid side of the interface after the ramp [Pa]
        t_ramp=0.1,  # ramp time of the inflow and the pressure [s]
        rho_s=1.0e3,  # solid density [kg/m^3]
        mu_s=mu_s,  # solid shear modulus [Pa]
        nu_s=nu_s,
        lambda_s=lambda_s,  # first Lame parameter of the solid [Pa]
        dx_s_id=2,  # solid cells
        extrapolation="laplace",
        extrapolation_sub_type="constant",
        alpha=1.0,  # diffusion of the Laplace mesh motion ("constant")
        delta=1.0e7,  # turtleFSI's scaling of the kinematic equation d_t = v in the solid
    )


def run_parameters(prm: dict[str, Any]) -> dict[str, Any]:
    """The ``parameters.json`` of a run: what postprocessing needs that the VTKHDF output doesn't hold.

    The step times and the mesh degree are in the VTKHDF file, so they are not repeated here. Keys:

    - ``rho_f`` [kg/m^3], ``mu_f`` [Pa s]: density and dynamic viscosity of the fluid
    - ``cell_tags``: ``fluid`` and ``solid``, the cell tag values of each domain
    - ``facet_tags``: ``inlet``, ``outlets`` (a list), ``solid_ends``, ``fsi`` (the fluid-solid interface)
      and ``outer_wall``, the facet tag values
    - ``solid_materials``: one entry for each solid cell tag, with its ``cell_tag``, ``model``, density ``rho_s``
      [kg/m^3] and the parameters of the model (for ``StVenantKirchhoff``: ``mu_s`` and ``lambda_s`` [Pa])
    """
    return {
        "rho_f": prm["rho_f"],
        "mu_f": prm["mu_f"],
        "cell_tags": {"fluid": prm["dx_f_id"], "solid": prm["dx_s_id"]},
        "facet_tags": {
            "inlet": prm["inlet_id"],
            "outlets": list(prm["outlet_ids"]),
            "solid_ends": prm["inlet_outlet_s_id"],
            "fsi": prm["fsi_id"],
            "outer_wall": prm["outer_wall_id"],
        },
        "solid_materials": [
            {
                "cell_tag": prm["dx_s_id"],
                "model": "StVenantKirchhoff",
                "rho_s": prm["rho_s"],
                "mu_s": prm["mu_s"],
                "lambda_s": prm["lambda_s"],
            }
        ],
    }


def read_legacy_mesh(
    mesh_path: str | Path, comm: MPI.Comm
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.MeshTags, dolfinx.mesh.MeshTags]:
    """Read a legacy dolfin mesh.h5 (``mesh``, ``domains``, ``boundaries``) as a dolfinx mesh with ghosted facets,
    its cell tags and its facet tags (facets marked 0 are left out)."""
    if comm.rank == 0:
        with h5py.File(mesh_path, "r") as f:
            x = f["mesh/coordinates"][:].astype(np.float64)
            cells = f["mesh/topology"][:].astype(np.int64)
            domain_cells = f["domains/topology"][:].astype(np.int64)
            domain_values = f["domains/values"][:].astype(np.int32)
            facets = f["boundaries/topology"][:].astype(np.int64)
            facet_values = f["boundaries/values"][:].astype(np.int32)
        marked = facet_values != 0
        facets, facet_values = facets[marked], facet_values[marked]
    else:
        x = np.empty((0, 3), dtype=np.float64)
        cells = domain_cells = np.empty((0, 4), dtype=np.int64)
        facets = np.empty((0, 3), dtype=np.int64)
        domain_values = facet_values = np.empty(0, dtype=np.int32)

    element = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,), dtype=np.float64))
    mesh = dolfinx.mesh.create_mesh(comm, cells, element, x, ghost_mode=dolfinx.mesh.GhostMode.shared_facet)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)

    def tags(dim: int, entities: npt.NDArray[np.int64], values: npt.NDArray[np.int32], name: str):
        local_entities, local_values = dolfinx.io.distribute_entity_data(mesh, dim, entities, values)
        adj = dolfinx.graph.adjacencylist(local_entities)
        mt = dolfinx.mesh.meshtags_from_entities(mesh, dim, adj, local_values.astype(np.int32))
        mt.name = name
        return mt

    cell_tags = tags(mesh.topology.dim, domain_cells, domain_values, "domains")
    facet_tags = tags(mesh.topology.dim - 1, facets, facet_values, "boundaries")
    return mesh, cell_tags, facet_tags


def ramp(t: float, t_ramp: float) -> float:
    """The cosine ramp of ``cylinder.py``, from 0 at t = 0 to 1 at t = t_ramp."""
    return -0.5 * np.cos(np.pi * t / t_ramp) + 0.5 if t < t_ramp else 1.0


def _failure(snes: PETSc.SNES) -> str:
    """Why ``snes`` stopped: its reason, its linear solver's and, for MUMPS, the factorization's error codes."""
    ksp = snes.getKSP()
    text = (f"SNES reason {snes.getConvergedReason()} after {snes.getIterationNumber()} iterations, "
            f"KSP reason {ksp.getConvergedReason()}")
    pc = ksp.getPC()
    if pc.getType() == "lu" and pc.getFactorSolverType() == "mumps":
        factor = pc.getFactorMatrix()
        text += f", MUMPS INFOG(1) {factor.getMumpsInfog(1)} and INFOG(2) {factor.getMumpsInfog(2)}"
    return text


def solve(mesh_path: str | Path, folder: str | Path, comm: MPI.Comm = MPI.COMM_WORLD, verbose: bool = True,
          **overrides: Any) -> dict[str, Any]:
    """Run the cylinder problem on the mesh at ``mesh_path`` and write the output to ``folder``.

    Keyword arguments override the parameters of :func:`cylinder_parameters`, e.g. ``T=0.002, theta=0.51`` as the
    post-processing tests run turtleFSI. Returns the parameters of the run.
    """
    prm = cylinder_parameters()
    unknown = set(overrides) - set(prm)
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")
    prm.update(overrides)
    prm["mesh_path"] = str(mesh_path)
    folder = Path(folder)

    def log(*args):
        if verbose and comm.rank == 0:
            print(*args, flush=True)

    mesh, cell_tags, facet_tags = read_legacy_mesh(mesh_path, comm)
    tdim = mesh.topology.dim
    gdim = mesh.geometry.dim

    # Fluid submesh, for the pressure
    fluid_cells = cell_tags.find(prm["dx_f_id"])
    fluid_mesh, fluid_map, _, _ = dolfinx.mesh.create_submesh(mesh, tdim, fluid_cells)
    entity_maps = [fluid_map]

    # Measures. compute_interface_data orders each interface facet (fluid cell, its local facet, solid cell, its
    # local facet), since the fluid has the lower marker. The pressure load acts on the solid side
    metadata = {"quadrature_degree": prm["quadrature_degree"]}
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=cell_tags, metadata=metadata)
    dx_f, dx_s = dx(prm["dx_f_id"]), dx(prm["dx_s_id"])
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags, metadata=metadata)
    num_facets_owned = mesh.topology.index_map(tdim - 1).size_local
    interface_facets = facet_tags.find(prm["fsi_id"])
    interface_facets = interface_facets[interface_facets < num_facets_owned]
    idata = scifem.compute_interface_data(cell_tags, interface_facets)
    ds_if_solid = ufl.Measure("ds", domain=mesh, metadata=metadata,
                              subdomain_data=[(prm["fsi_id"], idata[:, 2:].flatten())])(prm["fsi_id"])

    # Function spaces and functions: displacement d, velocity v (whole mesh), pressure p (fluid)
    D = dolfinx.fem.functionspace(mesh, ("Lagrange", prm["d_deg"], (gdim,)))
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", prm["v_deg"], (gdim,)))
    Q = dolfinx.fem.functionspace(fluid_mesh, ("Lagrange", prm["p_deg"]))
    W = ufl.MixedFunctionSpace(D, V, Q)
    d, v, p = dolfinx.fem.Function(D, name="displacement"), dolfinx.fem.Function(V, name="velocity"), \
        dolfinx.fem.Function(Q, name="pressure")
    d_old, v_old = dolfinx.fem.Function(D), dolfinx.fem.Function(V)
    phi, psi, gamma = ufl.TestFunctions(W)

    # Constants
    def const(value: float) -> dolfinx.fem.Constant:
        return dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(value))

    rho_f, mu_f, rho_s = const(prm["rho_f"]), const(prm["mu_f"]), const(prm["rho_s"])
    mu_s, lambda_s = const(prm["mu_s"]), const(prm["lambda_s"])
    k, theta = const(prm["dt"]), const(prm["theta"])
    alpha, delta = const(prm["alpha"]), const(prm["delta"])
    P_interface = const(0.0)

    # Residual: turtleFSI's fluid.py, solid.py and laplace.py, on the reference domain
    Id = ufl.Identity(gdim)

    def F_(d):
        return Id + ufl.grad(d)

    def J_(d):
        return ufl.det(F_(d))

    def sigma_f_u(v, d):
        return mu_f * (ufl.grad(v) * ufl.inv(F_(d)) + ufl.inv(F_(d)).T * ufl.grad(v).T)

    def piola1(d):  # St. Venant-Kirchhoff, P = F S
        E = 0.5 * (F_(d).T * F_(d) - Id)
        return F_(d) * (2 * mu_s * E + lambda_s * ufl.tr(E) * Id)

    th0, th1 = theta, 1 - theta
    J, J_old = J_(d), J_(d_old)
    Finv, Finv_old = ufl.inv(F_(d)), ufl.inv(F_(d_old))

    # Fluid: ALE Navier-Stokes, theta scheme, pressure and incompressibility implicit
    R = rho_f / k * ufl.inner((th0 * J + th1 * J_old) * (v - v_old), psi) * dx_f
    R += th0 * rho_f * ufl.inner(ufl.grad(v) * Finv * J * v, psi) * dx_f
    R += th1 * rho_f * ufl.inner(ufl.grad(v_old) * Finv_old * J_old * v_old, psi) * dx_f
    R -= rho_f / k * ufl.inner(J * ufl.grad(v) * Finv * (d - d_old), psi) * dx_f
    R += ufl.inner(J * (-p * Id) * Finv.T, ufl.grad(psi)) * dx_f
    R += th0 * ufl.inner(J * sigma_f_u(v, d) * Finv.T, ufl.grad(psi)) * dx_f
    R += th1 * ufl.inner(J_old * sigma_f_u(v_old, d_old) * Finv_old.T, ufl.grad(psi)) * dx_f
    R += ufl.inner(ufl.div(J * Finv * v), gamma) * dx_f

    # Solid: momentum with the first Piola-Kirchhoff stress, and d_t = v scaled by delta * rho_s
    R += rho_s / k * ufl.inner(v - v_old, psi) * dx_s
    R += th0 * ufl.inner(piola1(d), ufl.grad(psi)) * dx_s + th1 * ufl.inner(piola1(d_old), ufl.grad(psi)) * dx_s
    R += delta * rho_s * (ufl.inner((d - d_old) / k, phi) - ufl.inner(th0 * v + th1 * v_old, phi)) * dx_s

    # Mesh motion: Laplace in the fluid ("constant": alpha = 1)
    R += alpha * ufl.inner(ufl.grad(d), ufl.grad(phi)) * dx_f

    # cylinder.py: a pressure on the solid side of the interface, n the outward normal of the solid
    n = ufl.FacetNormal(mesh)
    R += P_interface * ufl.inner(n, psi) * ds_if_solid

    # Boundary conditions of cylinder.py: parabolic inflow, v = 0 on the solid ends, d = 0 on inlet and ends
    fdim = tdim - 1

    def dofs(space, marker):
        return dolfinx.fem.locate_dofs_topological(space, fdim, facet_tags.find(marker))

    def assemble(form) -> float:
        return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(form)), op=MPI.SUM)

    dsi = ds(prm["inlet_id"])
    x = ufl.SpatialCoordinate(mesh)
    inlet_area = assemble(1.0 * dsi)
    inlet_center = np.array([assemble(x[i] * dsi) for i in range(gdim)]) / inlet_area
    inlet_normal = np.array([assemble(n[i] * dsi) for i in range(gdim)])
    inlet_normal /= np.linalg.norm(inlet_normal)
    inlet_radius = np.sqrt(inlet_area / np.pi)
    v_inflow = dolfinx.fem.Function(V)

    def set_inflow(t: float):
        v_max = ramp(t, prm["t_ramp"]) * prm["v_max_final"]
        v_inflow.interpolate(lambda x: -inlet_normal[:, None] * v_max * (
            1 - np.sum((x - inlet_center[:, None]) ** 2, axis=0) / inlet_radius**2))

    zero_v, zero_d = dolfinx.fem.Function(V), dolfinx.fem.Function(D)
    bcs = [
        dolfinx.fem.dirichletbc(v_inflow, dofs(V, prm["inlet_id"])),
        dolfinx.fem.dirichletbc(zero_d, dofs(D, prm["inlet_id"])),
        dolfinx.fem.dirichletbc(zero_v, dofs(V, prm["inlet_outlet_s_id"])),
        dolfinx.fem.dirichletbc(zero_d, dofs(D, prm["inlet_outlet_s_id"])),
        dolfinx.fem.dirichletbc(zero_d, dofs(D, prm["rigid_id"])),
    ]

    problem = dolfinx.fem.petsc.NonlinearProblem(
        ufl.extract_blocks(R), [d, v, p], bcs=bcs, entity_maps=entity_maps,
        petsc_options_prefix="vasp_fenicsx_cylinder_",
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            # Room for delayed pivots of the saddle point: with MUMPS's 20% the factorization sometimes runs out of
            # workspace (INFOG(1) = -9), depending on the parallel ordering
            "mat_mumps_icntl_14": 100,
            "snes_linesearch_type": "none",
            "snes_max_it": prm["max_it"],
        },
    )

    # turtleFSI's stopping rule (newtonsolver.py): after an update, stop if the residual norm before it was below
    # atol, or the L2 norm (a function norm, as dolfin's norm(u, "l2")) of the update is below rtol
    d_prev, v_prev, p_prev = dolfinx.fem.Function(D), dolfinx.fem.Function(V), dolfinx.fem.Function(Q)
    update_forms = [
        dolfinx.fem.form(ufl.inner(d - d_prev, d - d_prev) * ufl.dx(domain=mesh)
                         + ufl.inner(v - v_prev, v - v_prev) * ufl.dx(domain=mesh)),
        dolfinx.fem.form((p - p_prev) ** 2 * ufl.dx(domain=fluid_mesh)),
    ]
    residual_before = [np.inf]
    last_update = [np.nan]

    def converged(snes, it, norms):
        residual = norms[2]
        stop = False
        if it > 0:
            update = np.sqrt(sum(comm.allreduce(dolfinx.fem.assemble_scalar(f), op=MPI.SUM) for f in update_forms))
            last_update[0] = update
            log(f"  Newton iteration {it - 1}: residual {residual_before[0]:.3e}, update {update:.3e}")
            stop = residual_before[0] < prm["atol"] or update < prm["rtol"]
        residual_before[0] = residual
        for prev, current in ((d_prev, d), (v_prev, v), (p_prev, p)):
            prev.x.array[:] = current.x.array
        if stop:
            return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS
        if it >= prm["max_it"]:
            return PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT
        return PETSc.SNES.ConvergedReason.ITERATING

    problem.solver.setConvergenceTest(converged)

    # Output: the mesh with a degree-2 coordinate element, so that P2 data is written at its nodes
    output_path = folder / "fsi.vtkhdf"
    if comm.rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    mesh_out = reconstruct_mesh(mesh, 2)
    # The mesh gets the time of the first written step (t accumulated as in the time loop), so that the file has
    # no step without data at t = 0
    t_first = 0.0
    for _ in range(prm["save_step"]):
        t_first += prm["dt"]
    io4dolfinx.write_mesh(output_path, mesh_out, time=t_first, backend="vtkhdf")
    io4dolfinx.write_meshtags(output_path, mesh_out, cell_tags, meshtag_name="domains", backend="vtkhdf")
    io4dolfinx.write_meshtags(output_path, mesh_out, facet_tags, meshtag_name="boundaries", backend="vtkhdf")
    num_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    all_cells = np.arange(num_cells, dtype=np.int32)
    fluid_cells_sub = fluid_map.sub_topology_to_topology(fluid_cells, inverse=True)
    d_out = dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh_out, gdim), name="displacement")
    v_out = dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh_out, gdim), name="velocity")
    p_out = dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh_out, 1), name="pressure")

    def write(t: float):
        d_out.interpolate(d, cells0=all_cells, cells1=all_cells)
        v_out.interpolate(v, cells0=all_cells, cells1=all_cells)
        p_out.interpolate(p, cells0=fluid_cells_sub, cells1=fluid_cells)
        for f in (d_out, v_out, p_out):
            f.x.scatter_forward()
            io4dolfinx.write_point_data(output_path, f, time=t, mode=io4dolfinx.FileMode.append,
                                        backend_args=None, backend="vtkhdf")

    # Time loop, as turtleFSI's monolithic.py, including its condition, which takes one step past T
    t, step = 0.0, 0
    while t <= prm["T"] + prm["dt"] / 10:
        t += prm["dt"]
        step += 1
        log(f"t = {t:.6g}")
        set_inflow(t)
        P_interface.value = ramp(t, prm["t_ramp"]) * prm["P_final"]
        d_old.x.array[:] = d.x.array
        v_old.x.array[:] = v.x.array
        problem.solve()
        if cast(int, problem.solver.getConvergedReason()) <= 0:  # the stubs type it as an enum class
            raise RuntimeError(f"Newton failed at t = {t:.6g}: {_failure(problem.solver)}, last residual "
                               f"{residual_before[0]:.3e} and update {last_update[0]:.3e}")
        if step % prm["save_step"] == 0:
            write(t)

    if comm.rank == 0:
        (folder / "parameters.json").write_text(json.dumps(run_parameters(prm), indent=4))
    comm.barrier()
    return prm


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh-path", required=True, help="legacy dolfin mesh.h5 of the cylinder")
    parser.add_argument("--folder", required=True, help="output folder")
    parser.add_argument("-T", type=float, help="end time")
    parser.add_argument("--dt", type=float, help="time step")
    parser.add_argument("--theta", type=float, help="theta scheme parameter")
    args = parser.parse_args()
    overrides = {name: value for name, value in (("T", args.T), ("dt", args.dt), ("theta", args.theta))
                 if value is not None}
    solve(args.mesh_path, args.folder, **overrides)


if __name__ == "__main__":
    main()
