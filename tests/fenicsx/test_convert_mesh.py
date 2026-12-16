# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
from pathlib import Path

import dolfinx
import h5py
import numpy as np
import pytest
from mpi4py import MPI

from vasp.preprocessing.convert_mesh import convert_mesh, default_xdmf_path, main
from vasp.simulations_fenicsx.cylinder import read_legacy_mesh

DATA = Path(__file__).parents[1] / "test_data"


def _summary(mesh, cell_tags, facet_tags):
    """The owned cells, points and tags of all ranks, in the numbering of the input file and sorted by it."""
    comm = mesh.comm
    node_ids = mesh.geometry.input_global_indices
    n_cells = mesh.topology.index_map(3).size_local
    n_nodes = mesh.geometry.index_map().size_local
    n_facets = mesh.topology.index_map(2).size_local
    cell_ids = mesh.topology.original_cell_index[:n_cells]

    owned_ct = cell_tags.indices < n_cells
    owned_ft = facet_tags.indices < n_facets
    facets = dolfinx.mesh.entities_to_geometry(mesh, 2, facet_tags.indices[owned_ft])
    local = {
        "cells": (cell_ids, node_ids[mesh.geometry.dofmaps[0][:n_cells]]),
        "x": (node_ids[:n_nodes], mesh.geometry.x[:n_nodes]),
        "cell_tags": (mesh.topology.original_cell_index[cell_tags.indices[owned_ct]], cell_tags.values[owned_ct]),
    }
    out = {}
    for key, (ids, values) in local.items():
        ids = np.concatenate(comm.allgather(ids))
        values = np.concatenate(comm.allgather(values))
        order = np.argsort(ids)
        assert np.array_equal(ids[order], np.arange(len(ids))), key
        out[key] = values[order]
    # Facets by their sorted input node ids
    keys = np.concatenate(comm.allgather(np.sort(node_ids[facets], axis=1)))
    values = np.concatenate(comm.allgather(facet_tags.values[owned_ft]))
    order = np.lexsort(keys.T[::-1])
    out["facets"], out["facet_tags"] = keys[order], values[order]
    return out


@pytest.mark.parametrize("mesh_path", [DATA / "cylinder" / "cylinder.h5", DATA / "aneurysm" / "small_aneurysm.h5"])
def test_convert_mesh(mesh_path, shared_tmp_path):
    comm = MPI.COMM_WORLD
    xdmf_path = shared_tmp_path / f"{mesh_path.stem}.xdmf"
    if comm.rank == 0:
        convert_mesh(mesh_path, xdmf_path)
    comm.barrier()

    with dolfinx.io.XDMFFile(comm, xdmf_path, "r") as xdmf:
        mesh = xdmf.read_mesh(name="mesh")
        mesh.topology.create_connectivity(2, 3)
        cell_tags = xdmf.read_meshtags(mesh, name="cell_tags")
        facet_tags = xdmf.read_meshtags(mesh, name="facet_tags")
    assert (cell_tags.name, facet_tags.name) == ("cell_tags", "facet_tags")
    converted = _summary(mesh, cell_tags, facet_tags)
    reference = _summary(*read_legacy_mesh(mesh_path, comm))
    for key in reference:
        np.testing.assert_array_equal(converted[key], reference[key], err_msg=key)

    # The tag values and counts of the input file, without the facets marked 0
    with h5py.File(mesh_path, "r") as f:
        domains = f["domains/values"][:]
        boundaries = f["boundaries/values"][:]
    for values, expected in ((converted["cell_tags"], domains), (converted["facet_tags"], boundaries[boundaries > 0])):
        tags, counts = np.unique(values, return_counts=True)
        expected_tags, expected_counts = np.unique(expected, return_counts=True)
        np.testing.assert_array_equal(tags, expected_tags)
        np.testing.assert_array_equal(counts, expected_counts)


def test_main(shared_tmp_path):
    comm = MPI.COMM_WORLD
    mesh_path = shared_tmp_path / "mesh.h5"
    if comm.rank == 0:
        mesh_path.write_bytes((DATA / "cylinder" / "cylinder.h5").read_bytes())
        main([str(mesh_path)])
        # <mesh>.xdmf would write its data over the input
        with pytest.raises(ValueError, match="would write its data"):
            main([str(mesh_path), str(mesh_path.with_suffix(".xdmf"))])
    comm.barrier()
    xdmf_path = default_xdmf_path(mesh_path)
    assert xdmf_path.name == "mesh_tagged.xdmf" and xdmf_path.with_suffix(".h5").is_file()
    with dolfinx.io.XDMFFile(comm, xdmf_path, "r") as xdmf:
        mesh = xdmf.read_mesh(name="mesh")
    assert mesh.topology.index_map(3).size_global == 1647
