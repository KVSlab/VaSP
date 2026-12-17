# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Regression test of the hemodynamic indices of #248 (trapezoidal time averages, no first TWSSG term, 0 where a
denominator is 0), through vaspx-compute-hemo on a unit cube.

The velocity u = (g(t) (z - z^2 / 2), 0, 0) is quadratic, so P2 holds it exactly, and its WSS on the wall z = 0
is (mu g(t), 0, 0). Each g is linear in time between the samples, where the trapezoidal rule is exact, so every
index is known in closed form. ``tests/test_hemodynamic_indices_v11.py`` runs the same cases on the legacy tool.
"""
import json
from pathlib import Path

import dolfinx
import numpy as np
import pytest

MU = 3.5e-3
WALL, CAP_LEFT, CAP_RIGHT, OTHER = 22, 2, 3, 4

# g at the sample times, and the expected indices in units of mu (TAWSS, TWSSG) or 1 / mu (RRT, ECAP)
CASES = {
    # TAWSS is the exact mean of 1 + t over the uneven steps, and TWSSG the mean of |g'| = 1
    "linear": dict(times=[0.0, 0.1, 0.25, 0.3, 0.6], g=lambda t: 1 + t,
                   TAWSS=1.3, OSI=0.0, RRT=1 / 1.3, ECAP=0.0, TWSSG=1.0),
    # v1.1 adds |tau_0| / dt for its first step to TWSSG
    "constant": dict(times=[0.0, 0.1, 0.2, 0.3], g=lambda t: 2.0 + 0 * t,
                     TAWSS=2.0, OSI=0.0, RRT=0.5, ECAP=0.0, TWSSG=0.0),
    # No WSS: OSI, RRT and ECAP are 0 rather than 0 / 0 (NaN in v1.1)
    "zero": dict(times=[0.0, 0.1, 0.2], g=lambda t: 0 * t,
                 TAWSS=0.0, OSI=0.0, RRT=0.0, ECAP=0.0, TWSSG=0.0),
    # g = t - 0.3 changes sign at a sample: <g> = 0.08 / 0.8 = 0.1, <|g|> = 0.17 / 0.8 = 0.2125
    "reversing": dict(times=[0.0, 0.1, 0.3, 0.5, 0.8], g=lambda t: t - 0.3,
                      TAWSS=0.2125, OSI=0.5 * (1 - 0.1 / 0.2125), RRT=10.0,
                      ECAP=0.5 * (1 - 0.1 / 0.2125) / 0.2125, TWSSG=1.0),
}
SCALE = {"TAWSS": MU, "OSI": 1.0, "RRT": 1 / MU, "ECAP": 1 / MU, "TWSSG": MU}


def write_cube_run(folder: Path, times, g) -> int:
    """A run folder on a unit cube of tetrahedra, all fluid, with the velocity above at ``times`` and a zero
    displacement. Facet tags: the wall z = 0, the caps x = 0 and x = 1, and the other faces. Returns the number of
    wall facets."""
    import io4dolfinx
    import scifem.mesh
    from fenicsx_compat.mesh import reconstruct_mesh
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    tdim, fdim = mesh.topology.dim, mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    midpoints = dolfinx.mesh.compute_midpoints(mesh, fdim, facets)
    values = np.full(len(facets), OTHER, dtype=np.int32)
    values[np.isclose(midpoints[:, 0], 0.0)] = CAP_LEFT
    values[np.isclose(midpoints[:, 0], 1.0)] = CAP_RIGHT
    values[np.isclose(midpoints[:, 2], 0.0)] = WALL
    facet_tags = dolfinx.mesh.meshtags(mesh, fdim, facets, values)
    num_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    cell_tags = dolfinx.mesh.meshtags(mesh, tdim, np.arange(num_cells, dtype=np.int32),
                                      np.ones(num_cells, dtype=np.int32))

    path = folder / "fsi.vtkhdf"
    if comm.rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
        parameters = {"rho_f": 1000.0, "mu_f": MU, "cell_tags": {"fluid": 1},
                      "facet_tags": {"fsi": WALL, "cap_left": CAP_LEFT, "cap_right": CAP_RIGHT, "other": OTHER}}
        (folder / "parameters.json").write_text(json.dumps(parameters))
    comm.barrier()
    mesh2 = reconstruct_mesh(mesh, 2)
    io4dolfinx.write_mesh(path, mesh2, time=times[0], backend="vtkhdf")
    io4dolfinx.write_meshtags(path, mesh2, cell_tags, meshtag_name="domains", backend="vtkhdf")
    io4dolfinx.write_meshtags(path, mesh2, facet_tags, meshtag_name="boundaries", backend="vtkhdf")
    u = dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh2, 3), name="velocity")
    d = dolfinx.fem.Function(u.function_space, name="displacement")
    z = mesh2.geometry.x[:, 2]
    for t in times:
        u_values = np.zeros((len(z), 3))
        u_values[:, 0] = g(t) * (z - z**2 / 2)
        u.x.array[:] = u_values.ravel()
        for f in (u, d):
            io4dolfinx.write_point_data(path, f, time=t, mode=io4dolfinx.FileMode.append, backend_args=None,
                                        backend="vtkhdf")
    owned = facets < mesh.topology.index_map(fdim).size_local
    return comm.allreduce(int(np.count_nonzero((values == WALL) & owned)), op=MPI.SUM)


@pytest.mark.parametrize("case", CASES)
def test_indices(case, shared_tmp_path):
    from mpi4py import MPI

    from vasp.postprocessing.postprocessing_fenicsx.compute_hemodynamics import main
    from vasp.postprocessing.vtkhdf import VTKHDFFile

    c = CASES[case]
    folder = shared_tmp_path / case
    num_wall = write_cube_run(folder, c["times"], c["g"])
    main(["--folder", str(folder)])

    if MPI.COMM_WORLD.rank == 0:
        output = folder / "postprocessing"
        with VTKHDFFile(output / "wss.vtkhdf") as f:
            offsets, connectivity, _ = f.cells()
            corners = f.points()[connectivity[offsets[:-1, None] + np.arange(3)]]
            # Only the wall: the caps and the top carry other WSS
            assert len(corners) == num_wall == 8
            np.testing.assert_allclose(corners[:, :, 2], 0.0, atol=1e-14)
            for k, t in enumerate(c["times"]):
                wss = f.read_cell_data("WSS", k)
                np.testing.assert_allclose(wss, np.tile([MU * c["g"](t), 0, 0], (num_wall, 1)), atol=1e-14)
        with VTKHDFFile(output / "hemodynamic_indices.vtkhdf") as f:
            for name, scale in SCALE.items():
                np.testing.assert_allclose(f.read_cell_data(name, 0), c[name] * scale, rtol=1e-10, atol=1e-14,
                                           err_msg=name)
