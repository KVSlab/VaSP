# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Convert a legacy dolfin ``mesh.h5`` to an XDMF mesh with the meshtags ``cell_tags`` and ``facet_tags``.

The output has the layout of dolfinx's ``XDMFFile.write_mesh`` and ``write_meshtags``, so that dolfinx reads it
with ``read_mesh(name="mesh")`` and ``read_meshtags(mesh, name="cell_tags")`` (or ``"facet_tags"``). Only h5py
and numpy are needed, so it runs in the legacy environment while meshing and in the FEniCSx environment.

Any cell type of legacy dolfin works: it comes from the ``celltype`` attribute dolfin writes on each topology.
The points and cells keep the order of ``mesh.h5``, and the tag values are kept as they are. Facets marked 0
are left out of ``facet_tags``. ``cell_tags`` refers to the topology of the mesh instead of repeating it.
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

_XI = "https://www.w3.org/2001/XInclude"
ET.register_namespace("xi", _XI)

# Legacy dolfin cell type: (XDMF TopologyType, topological dimension). dolfin's HDF5 files already have the
# vertices of quadrilaterals and hexahedra in the order of XDMF (and VTK).
_CELL_TYPES = {"point": ("PolyVertex", 0), "interval": ("PolyLine", 1), "triangle": ("Triangle", 2),
               "quadrilateral": ("Quadrilateral", 2), "tetrahedron": ("Tetrahedron", 3),
               "hexahedron": ("Hexahedron", 3)}


def default_xdmf_path(mesh_path: str | Path) -> Path:
    """``<mesh>_tagged.xdmf`` next to ``<mesh>.h5``: ``<mesh>.xdmf`` would put its data in ``<mesh>.h5``."""
    mesh_path = Path(mesh_path)
    return mesh_path.with_name(mesh_path.stem + "_tagged.xdmf")


def _cell_type(topology: h5py.Dataset) -> str:
    cell_type = topology.attrs.get("celltype", b"")
    cell_type = cell_type.decode() if isinstance(cell_type, bytes) else str(cell_type)
    if cell_type not in _CELL_TYPES:
        raise ValueError(f"{topology.file.filename}:{topology.name} has an unknown cell type {cell_type!r}")
    return cell_type


def _data_item(parent: ET.Element, shape: tuple[int, ...], path: str, **attrs: str) -> None:
    item = ET.SubElement(parent, "DataItem", {"Dimensions": " ".join(map(str, shape)), **attrs, "Format": "HDF"})
    item.text = path


def _topology(parent: ET.Element, cell_type: str, shape: tuple[int, ...], path: str) -> None:
    topology = ET.SubElement(parent, "Topology", TopologyType=_CELL_TYPES[cell_type][0],
                             NumberOfElements=str(shape[0]), NodesPerElement=str(shape[1]))
    _data_item(topology, shape, path, NumberType="Int")


def _tags(domain: ET.Element, name: str, cell_type: str, shape: tuple[int, ...], h5: str, topology: str) -> None:
    """A grid in the layout of dolfinx's ``XDMFFile.write_meshtags``, on the geometry of the mesh."""
    grid = ET.SubElement(domain, "Grid", Name=name, GridType="Uniform")
    ET.SubElement(grid, f"{{{_XI}}}include", xpointer="xpointer(/Xdmf/Domain/Grid/Geometry)")
    _topology(grid, cell_type, shape, f"{h5}:{topology}")
    attribute = ET.SubElement(grid, "Attribute", Name=name, AttributeType="Scalar", Center="Cell")
    _data_item(attribute, (shape[0], 1), f"{h5}:/MeshTags/{name}/Values")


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
        cell_type, domain_type, facet_type = (_cell_type(f[f"{name}/topology"])
                                              for name in ("mesh", "domains", "boundaries"))
        tdim = _CELL_TYPES[cell_type][1]
        if tdim == 0 or domain_type != cell_type or _CELL_TYPES[facet_type][1] != tdim - 1:
            raise ValueError(f"{mesh_path} has {cell_type} cells, {domain_type} domains and {facet_type} "
                             "boundaries: the domains must be on the cells and the boundaries on the facets")
        x = f["mesh/coordinates"][:].astype(np.float64)
        cells = f["mesh/topology"][:].astype(np.int64)
        domain_cells = f["domains/topology"][:].astype(np.int64)
        domain_values = f["domains/values"][:].astype(np.int32)
        facets = f["boundaries/topology"][:].astype(np.int64)
        facet_values = f["boundaries/values"][:].astype(np.int32)
    marked = facet_values != 0
    facets, facet_values = facets[marked], facet_values[marked]
    if x.shape[1] == 1:  # XDMF has no 1D geometry: pad to 2D, as dolfinx does
        x = np.hstack([x, np.zeros_like(x)])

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
    root = ET.Element("Xdmf", Version="3.0")
    domain = ET.SubElement(root, "Domain")
    grid = ET.SubElement(domain, "Grid", Name="mesh", GridType="Uniform")
    _topology(grid, cell_type, cells.shape, f"{h5}:/Mesh/mesh/topology")
    geometry = ET.SubElement(grid, "Geometry", GeometryType="XYZ" if x.shape[1] == 3 else "XY")
    _data_item(geometry, x.shape, f"{h5}:/Mesh/mesh/geometry")
    _tags(domain, "cell_tags", cell_type, domain_cells.shape, h5, cell_topology)
    _tags(domain, "facet_tags", facet_type, facets.shape, h5, "/MeshTags/facet_tags/topology")
    tree = ET.ElementTree(root)
    ET.indent(tree)
    tree.write(xdmf_path, encoding="utf-8", xml_declaration=True)
    return xdmf_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mesh", type=Path, help="legacy dolfin mesh.h5 (mesh, domains, boundaries)")
    parser.add_argument("output", type=Path, nargs="?",
                        help="output .xdmf file, with its data in the .h5 file of the same name "
                             "(default: <mesh>_tagged.xdmf)")
    args = parser.parse_args(argv)
    if _mpi_size() > 1:
        raise SystemExit("vaspx-convert-mesh runs on one process: under mpirun every rank would write the same "
                         "files at once. Run it without mpirun.")
    print(f"Wrote {convert_mesh(args.mesh, args.output)}")


def _mpi_size() -> int:
    """The number of MPI processes, 1 without mpi4py (which the conversion itself doesn't need)."""
    try:
        from mpi4py import MPI
    except ImportError:
        return 1
    return MPI.COMM_WORLD.size


if __name__ == "__main__":
    main()
