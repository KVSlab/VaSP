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
    """Copy ``source`` with its points in another order, as a run on another number of ranks writes them.
    Returns ``perm``, with new point i the old point ``perm[i]``."""
    shutil.copy(source, target)
    with h5py.File(target, "r+") as f:
        grid = f["VTKHDF/mesh"]
        n = grid["Points"].shape[0]
        perm = np.random.default_rng(seed).permutation(n)
        grid["Points"][:] = grid["Points"][:][perm]
        old_to_new = np.argsort(perm)
        grid["Connectivity"][:] = old_to_new[grid["Connectivity"][:]]
        for name, data in grid["PointData"].items():
            values = data[:].reshape(-1, n, data.shape[1])
            data[:] = values[:, perm].reshape(data.shape)
    return perm


@pytest.fixture
def permute_points():
    return _permuted_copy
