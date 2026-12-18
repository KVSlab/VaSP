# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Tests of the fixtures of conftest.py."""
import dolfinx
import io4dolfinx
import numpy as np
import ufl
from mpi4py import MPI


def _integrals(path, comm) -> dict[str, float]:
    """Numbers of a run's output that don't depend on how its points are numbered: for each tag value, the number of
    entities and the integrals of 1 and x_i^2 over them, and the L2 norm of each field at each step."""
    times = io4dolfinx.read_timestamps(path, comm, "velocity", backend="vtkhdf")
    mesh = io4dolfinx.read_mesh(path, comm, backend="vtkhdf", time=times[0])
    domains = io4dolfinx.read_meshtags(path, mesh, "domains", backend="vtkhdf")
    boundaries = io4dolfinx.read_meshtags(path, mesh, "boundaries", backend="vtkhdf")
    x = ufl.SpatialCoordinate(mesh)

    def integral(form) -> float:
        return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(form)), op=MPI.SUM)

    result = {}
    for tags in (domains, boundaries):
        dim = tags.dim
        num_owned = mesh.topology.index_map(dim).size_local
        if dim == mesh.topology.dim:
            measures = [ufl.Measure("dx", domain=mesh, subdomain_data=tags)]
        else:  # exterior and interior facets (the interface)
            measures = [ufl.Measure("ds", domain=mesh, subdomain_data=tags),
                        ufl.Measure("dS", domain=mesh, subdomain_data=tags)]
        for value in np.unique(np.concatenate(comm.allgather(tags.values))):
            entities = tags.find(value)
            result[f"{tags.name} {value} count"] = comm.allreduce(np.count_nonzero(entities < num_owned))
            for name, f in [("1", ufl.as_ufl(1.0))] + [(f"x{i}^2", x[i] ** 2) for i in range(3)]:
                result[f"{tags.name} {value} {name}"] = sum(
                    integral((f("+") if m.integral_type() == "interior_facet" else f) * m(int(value)))
                    for m in measures)
    for name in ("displacement", "velocity", "pressure"):
        for t in times:
            u = io4dolfinx.read_point_data(path, name=name, mesh=mesh, time=t, backend="vtkhdf")
            result[f"{name} {t}"] = integral(ufl.inner(u, u) * ufl.dx(domain=mesh))
    return result


def test_permuted_copy_holds_the_same_mesh_tags_and_data(cylinder_run, shared_tmp_path, permute_points):
    """The permuted copy reads as the same mesh, with the same tags and point data, as the original."""
    comm = MPI.COMM_WORLD
    source, target = cylinder_run / "fsi.vtkhdf", shared_tmp_path / "permuted.vtkhdf"
    if comm.rank == 0:
        perm = permute_points(source, target, seed=1)
        assert not np.array_equal(perm, np.arange(perm.size))
    comm.barrier()
    original, permuted = _integrals(source, comm), _integrals(target, comm)
    assert original.keys() == permuted.keys()
    assert original["domains 2 count"] == 519 and original["boundaries 22 1"] > 0
    for key, value in original.items():
        np.testing.assert_allclose(permuted[key], value, rtol=1e-12, err_msg=key)
