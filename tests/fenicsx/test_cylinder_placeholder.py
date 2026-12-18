# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
import json
from pathlib import Path

import dolfinx
import io4dolfinx
import numpy as np
from mpi4py import MPI

from vasp.simulations_fenicsx import cylinder

MESH_PATH = Path(__file__).parents[1] / "test_data" / "cylinder" / "cylinder.h5"


def max_norm(u: dolfinx.fem.Function) -> float:
    """The largest pointwise norm of ``u`` over its owned dofs, on all ranks."""
    bs = u.function_space.dofmap.index_map_bs
    n = u.function_space.dofmap.index_map.size_local
    values = u.x.array[: n * bs].reshape(n, bs)
    local = np.linalg.norm(values, axis=1).max(initial=0.0)
    return MPI.COMM_WORLD.allreduce(local, op=MPI.MAX)


def test_cylinder_placeholder(shared_tmp_path):
    """Run the cylinder for the time steps of the post-processing tests and check the output."""
    comm = MPI.COMM_WORLD
    cylinder.solve(MESH_PATH, shared_tmp_path, comm=comm, verbose=False, T=0.002, theta=0.51)
    output = shared_tmp_path / "fsi.vtkhdf"

    # As turtleFSI, the time loop takes one step past T, and no step is written at t = 0
    times = io4dolfinx.read_timestamps(output, comm, "velocity", backend="vtkhdf")
    np.testing.assert_allclose(times, [0.001, 0.002, 0.003])

    parameters = json.loads((shared_tmp_path / "parameters.json").read_text())
    assert parameters == cylinder.run_parameters(cylinder.cylinder_parameters())
    assert parameters["mu_f"] == 3.5e-3 and parameters["cell_tags"] == {"fluid": 1, "solid": 2}
    assert parameters["facet_tags"]["fsi"] == 22

    mesh = io4dolfinx.read_mesh(output, comm, backend="vtkhdf", time=times[0])
    assert mesh.geometry.cmaps[0].degree == 2
    domains = io4dolfinx.read_meshtags(output, mesh, "domains", backend="vtkhdf")
    boundaries = io4dolfinx.read_meshtags(output, mesh, "boundaries", backend="vtkhdf")
    num_owned_cells = mesh.topology.index_map(mesh.topology.dim).size_local
    assert comm.allreduce(np.count_nonzero(domains.find(2) < num_owned_cells), op=MPI.SUM) == 519

    fields = {name: io4dolfinx.read_point_data(output, name=name, mesh=mesh, time=times[-1], backend="vtkhdf")
              for name in ("displacement", "velocity", "pressure")}

    # Dirichlet conditions: d = 0 on the fluid inlet and the solid ends, v = 0 on the solid ends, up to roundoff
    # of the Newton updates (|d| is about 1e-7 here)
    d, v, p = fields["displacement"], fields["velocity"], fields["pressure"]
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    for marker in (2, 11):
        dofs = dolfinx.fem.locate_dofs_topological(d.function_space, fdim, boundaries.find(marker))
        np.testing.assert_allclose(d.x.array.reshape(-1, 3)[dofs], 0.0, atol=1e-20)
    dofs = dolfinx.fem.locate_dofs_topological(v.function_space, fdim, boundaries.find(11))
    np.testing.assert_allclose(v.x.array.reshape(-1, 3)[dofs], 0.0, atol=1e-16)

    # The pressure is 0 at the nodes of the solid that are not on a fluid cell
    solid = dolfinx.fem.locate_dofs_topological(p.function_space, mesh.topology.dim, domains.find(2))
    fluid = dolfinx.fem.locate_dofs_topological(p.function_space, mesh.topology.dim, domains.find(1))
    assert np.all(p.x.array[np.setdiff1d(solid, fluid)] == 0.0)

    # Regression values of this solver. They agree with turtleFSI's to a relative 1e-3, the difference coming
    # from its Newton solver (see the cylinder module); converged tightly the two agree to 1e-12.
    np.testing.assert_allclose(max_norm(d), 8.907610991772582e-08, rtol=1e-6)
    np.testing.assert_allclose(max_norm(v), 0.0016459539822302391, rtol=1e-6)
    np.testing.assert_allclose(max_norm(p), 0.9181499921621777, rtol=1e-6)
