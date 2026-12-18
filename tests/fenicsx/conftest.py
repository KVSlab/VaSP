# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Tests of the FEniCSx (dolfinx) code. They are collected only where dolfinx is installed, so that the legacy
environment, in which CI runs ``pytest tests``, skips them. Run them from the repository root with
``python -m pytest tests/fenicsx``, in parallel with ``mpirun -n 2 python -m pytest -o addopts="" tests/fenicsx``."""
import importlib.util
import shutil
from pathlib import Path

import h5py
import numpy as np

import pytest

collect_ignore_glob = [] if importlib.util.find_spec("dolfinx") else ["test_*.py"]


@pytest.fixture
def shared_tmp_path(tmp_path: Path) -> Path:
    """``tmp_path`` of rank 0 on every rank, for tests run under MPI."""
    from mpi4py import MPI

    return Path(MPI.COMM_WORLD.bcast(str(tmp_path), root=0))


@pytest.fixture(scope="session")
def cylinder_run(tmp_path_factory) -> Path:
    """A run folder with the placeholder solver's output for the 3 steps of the post-processing tests."""
    from mpi4py import MPI

    from vasp.simulations_fenicsx import cylinder

    comm = MPI.COMM_WORLD
    folder = Path(comm.bcast(str(tmp_path_factory.mktemp("cylinder_run")), root=0))
    mesh_path = Path(__file__).parents[1] / "test_data" / "cylinder" / "cylinder.h5"
    cylinder.solve(mesh_path, folder, comm=comm, verbose=False, T=0.002, theta=0.51)
    return folder


def _permuted_copy(source: Path, target: Path, seed: int = 0) -> np.ndarray:
    """Copy ``source``, an io4dolfinx VTKHDF file, with its points in another order, as a run on another number of
    ranks writes them. Returns ``perm``, with new point i the old point ``perm[i]``.

    io4dolfinx writes one block for the mesh and one for each set of tags (``mesh_domains``, ...), which hard-link
    the mesh's ``Points`` but have their own ``Connectivity``. Every distinct ``Points`` is permuted once, and every
    ``Connectivity`` and ``PointData`` array of a block is remapped once, with the permutation of its block's
    points, so the copy holds the same mesh, tags and data as ``source``."""
    shutil.copy(source, target)
    with h5py.File(target, "r+") as f:

        def address(dataset) -> int:
            return h5py.h5o.get_info(dataset.id).addr

        def is_grid(block) -> bool:
            kind = block.attrs.get("Type") if isinstance(block, h5py.Group) else None
            return (kind.decode() if isinstance(kind, bytes) else kind) == "UnstructuredGrid"

        blocks = [block for block in f["VTKHDF"].values() if is_grid(block)]
        assert blocks, f"No UnstructuredGrid block in {source}"
        rng = np.random.default_rng(seed)
        perms: dict[int, np.ndarray] = {}  # address of a Points dataset: its permutation
        done: set[int] = set()  # addresses of the Connectivity and PointData arrays remapped
        for block in blocks:
            points = block["Points"]
            n = points.shape[0]
            if address(points) not in perms:
                perm = rng.permutation(n)
                points[:] = points[:][perm]
                perms[address(points)] = perm
            perm = perms[address(points)]
            if address(block["Connectivity"]) not in done:
                done.add(address(block["Connectivity"]))
                block["Connectivity"][:] = np.argsort(perm)[block["Connectivity"][:]]
            for data in block.get("PointData", {}).values():
                if address(data) not in done:
                    done.add(address(data))
                    values = data[:].reshape(-1, n, data.shape[1])
                    data[:] = values[:, perm].reshape(data.shape)
        # The points of the mesh's block, the one with the point data (the tags' blocks link to them)
        mesh_block = next((block for block in blocks if "PointData" in block), blocks[0])
        return perms[address(mesh_block["Points"])]


@pytest.fixture
def permute_points():
    return _permuted_copy
