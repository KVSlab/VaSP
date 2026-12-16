# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Convert a legacy dolfin ``mesh.h5`` to an XDMF mesh with the meshtags ``cell_tags`` and ``facet_tags``.

The output has the layout of dolfinx's ``XDMFFile.write_mesh`` and ``write_meshtags``, so that dolfinx reads it
with ``read_mesh(name="mesh")`` and ``read_meshtags(mesh, name="cell_tags")`` (or ``"facet_tags"``). Only h5py
and numpy are needed, so it runs in the legacy environment while meshing and in the FEniCSx environment.

The points and cells keep the order of ``mesh.h5``, and the tag values are kept as they are. Facets marked 0
are left out of ``facet_tags``. ``cell_tags`` refers to the topology of the mesh instead of repeating it.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

_XDMF = """<?xml version="1.0"?>
<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>
<Xdmf Version="3.0" xmlns:xi="https://www.w3.org/2001/XInclude">
  <Domain>
    <Grid Name="mesh" GridType="Uniform">
      <Topology TopologyType="Tetrahedron" NumberOfElements="{n_cells}" NodesPerElement="4">
        <DataItem Dimensions="{n_cells} 4" NumberType="Int" Format="HDF">{h5}:/Mesh/mesh/topology</DataItem>
      </Topology>
      <Geometry GeometryType="XYZ">
        <DataItem Dimensions="{n_points} 3" Format="HDF">{h5}:/Mesh/mesh/geometry</DataItem>
      </Geometry>
    </Grid>
{tags}  </Domain>
</Xdmf>
"""

_TAGS = """    <Grid Name="{name}" GridType="Uniform">
      <xi:include xpointer="xpointer(/Xdmf/Domain/Grid/Geometry)" />
      <Topology TopologyType="{cell_type}" NumberOfElements="{n}" NodesPerElement="{k}">
        <DataItem Dimensions="{n} {k}" NumberType="Int" Format="HDF">{h5}:{topology}</DataItem>
      </Topology>
      <Attribute Name="{name}" AttributeType="Scalar" Center="Cell">
        <DataItem Dimensions="{n} 1" Format="HDF">{h5}:/MeshTags/{name}/Values</DataItem>
      </Attribute>
    </Grid>
"""


def default_xdmf_path(mesh_path: str | Path) -> Path:
    """``<mesh>_tagged.xdmf`` next to ``<mesh>.h5``: ``<mesh>.xdmf`` would put its data in ``<mesh>.h5``."""
    mesh_path = Path(mesh_path)
    return mesh_path.with_name(mesh_path.stem + "_tagged.xdmf")


def convert_mesh(mesh_path: str | Path, xdmf_path: str | Path | None = None) -> Path:
    """Write the legacy dolfin mesh at ``mesh_path`` to ``xdmf_path`` (default :func:`default_xdmf_path`) and
    the ``.h5`` file of the same name. Returns the path of the XDMF file."""
    mesh_path = Path(mesh_path)
    xdmf_path = default_xdmf_path(mesh_path) if xdmf_path is None else Path(xdmf_path)
    if xdmf_path.suffix != ".xdmf":
        raise ValueError(f"The output must be an .xdmf file, got {xdmf_path}")
    h5_path = xdmf_path.with_suffix(".h5")
    if h5_path.resolve() == mesh_path.resolve():
        raise ValueError(f"{xdmf_path} would write its data to the input {mesh_path}")

    with h5py.File(mesh_path, "r") as f:
        missing = [name for name in ("mesh", "domains", "boundaries") if name not in f]
        if missing:
            raise ValueError(f"{mesh_path} has no {', '.join(missing)}: not a VaSP mesh")
        x = f["mesh/coordinates"][:].astype(np.float64)
        cells = f["mesh/topology"][:].astype(np.int64)
        domain_cells = f["domains/topology"][:].astype(np.int64)
        domain_values = f["domains/values"][:].astype(np.int32)
        facets = f["boundaries/topology"][:].astype(np.int64)
        facet_values = f["boundaries/values"][:].astype(np.int32)
    marked = facet_values != 0
    facets, facet_values = facets[marked], facet_values[marked]

    with h5py.File(h5_path, "w") as f:
        f["Mesh/mesh/geometry"] = x
        f["Mesh/mesh/topology"] = cells
        if np.array_equal(domain_cells, cells):
            cell_topology = "/Mesh/mesh/topology"
        else:
            cell_topology = "/MeshTags/cell_tags/topology"
            f[cell_topology] = domain_cells
        f["MeshTags/cell_tags/Values"] = domain_values[:, None]
        f["MeshTags/facet_tags/topology"] = facets
        f["MeshTags/facet_tags/Values"] = facet_values[:, None]

    h5 = h5_path.name
    tags = _TAGS.format(name="cell_tags", cell_type="Tetrahedron", n=len(domain_cells), k=4, h5=h5,
                        topology=cell_topology)
    tags += _TAGS.format(name="facet_tags", cell_type="Triangle", n=len(facets), k=3, h5=h5,
                         topology="/MeshTags/facet_tags/topology")
    xdmf_path.write_text(_XDMF.format(n_cells=len(cells), n_points=len(x), h5=h5, tags=tags))
    return xdmf_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mesh", type=Path, help="legacy dolfin mesh.h5 (mesh, domains, boundaries)")
    parser.add_argument("output", type=Path, nargs="?",
                        help="output .xdmf file, with its data in the .h5 file of the same name "
                             "(default: <mesh>_tagged.xdmf)")
    args = parser.parse_args(argv)
    print(f"Wrote {convert_mesh(args.mesh, args.output)}")


if __name__ == "__main__":
    main()
