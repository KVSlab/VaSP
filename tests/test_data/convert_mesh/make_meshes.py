# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Write the legacy dolfin meshes of ``tests/fenicsx/test_convert_mesh.py``: run in the legacy env (dolfin 2019.1).

Cells are tagged by the quadrant (2D) or octant (3D) of their midpoint, boundary facets by the side they lie on
(1 + 2 * axis + (1 at the upper end)), interior facets 0.
"""
from pathlib import Path

from dolfin import (CellType, HDF5File, MPI, MeshFunction, UnitCubeMesh, UnitIntervalMesh, UnitSquareMesh, cells,
                    facets)


def tag_and_write(mesh, path):
    d = mesh.topology().dim()
    domains = MeshFunction("size_t", mesh, d, 0)
    for c in cells(mesh):
        x = c.midpoint()
        domains[c] = 1 + sum(int(x[i] > 0.5) << i for i in range(d))
    boundaries = MeshFunction("size_t", mesh, d - 1, 0)
    for f in facets(mesh):
        x = f.midpoint()
        axis = next((i for i in range(d) if min(x[i], 1 - x[i]) < 1e-12), None)
        if axis is not None:
            boundaries[f] = 1 + 2 * axis + int(x[axis] > 0.5)
    with HDF5File(MPI.comm_world, str(path), "w") as f:
        f.write(mesh, "/mesh")
        f.write(domains, "/domains")
        f.write(boundaries, "/boundaries")


here = Path(__file__).parent
tag_and_write(UnitIntervalMesh(4), here / "interval.h5")
tag_and_write(UnitSquareMesh(4, 4), here / "triangle.h5")
tag_and_write(UnitSquareMesh.create(4, 4, CellType.Type.quadrilateral), here / "quadrilateral.h5")
tag_and_write(UnitCubeMesh(2, 2, 2), here / "tetrahedron.h5")
tag_and_write(UnitCubeMesh.create(2, 2, 2, CellType.Type.hexahedron), here / "hexahedron.h5")
