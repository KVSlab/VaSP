# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Simula Research Laboratory
"""Tests of the legacy spectral tools (``postprocessing_h5py``) on a synthetic turtleFSI run folder: the cylinder
mesh with sine waves of known frequency as velocity, displacement and pressure."""
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from vasp.postprocessing.postprocessing_h5py.postprocessing_h5py_common import create_transformed_matrix, \
    create_xdmf_file

MESH = Path(__file__).parent / "test_data" / "cylinder" / "cylinder.h5"
DT = 0.001
NUM_STEPS = 256
FREQUENCY = {"v": 100.0, "d": 150.0, "p": 200.0}


def signal(quantity: str, coords: np.ndarray, t: float) -> np.ndarray:
    """Point values at time ``t``: a sine of FREQUENCY[quantity] Hz, with a node-dependent amplitude."""
    amplitude = 1 + 1e3 * np.abs(coords[:, :1])
    wave = amplitude * np.sin(2 * np.pi * FREQUENCY[quantity] * t)
    return wave if quantity == "p" else wave * np.array([1.0, 0.5, 0.25])


def write_legacy_run(folder: Path, num_steps: int = NUM_STEPS) -> Path:
    """A turtleFSI results folder with save_deg=1, saving every step from t=DT."""
    (folder / "Mesh").mkdir(parents=True)
    (folder / "Visualization").mkdir()
    (folder / "Checkpoint").mkdir()
    shutil.copy(MESH, folder / "Mesh" / "mesh.h5")
    with h5py.File(MESH) as mesh:
        coords = mesh["mesh/coordinates"][:]
        topology = mesh["mesh/topology"][:]
    for quantity, name in [("v", "velocity"), ("d", "displacement"), ("p", "pressure")]:
        with h5py.File(folder / "Visualization" / f"{name}.h5", "w") as f:
            f["Mesh/0/mesh/geometry"] = coords
            f["Mesh/0/mesh/topology"] = topology
            for k in range(num_steps):
                f[f"VisualisationVector/{k}"] = signal(quantity, coords, (k + 1) * DT)
        create_xdmf_file(num_steps, DT, DT, len(topology), len(coords), "Scalar" if quantity == "p" else "Vector",
                         name, folder / "Visualization")
    parameters = {"dt": DT, "T": num_steps * DT, "save_deg": 1, "dx_f_id": 1, "dx_s_id": 2,
                  "fsi_region": [0.0, 0.0, 0.0, 0.0004]}
    (folder / "Checkpoint" / "default_variables.json").write_text(json.dumps(parameters))
    return folder


@pytest.fixture
def legacy_run(tmp_path: Path) -> Path:
    return write_legacy_run(tmp_path / "case" / "results")


def _coords(folder: Path) -> np.ndarray:
    with h5py.File(folder / "Mesh" / "mesh.h5") as f:
        return f["mesh/coordinates"][:]


@pytest.mark.parametrize("stride", [1, 3])
def test_transformed_matrix_has_a_column_per_step(legacy_run, tmp_path, stride):
    """One column per selected step, none left as zeros, holding the saved values."""
    output = tmp_path / "npz"
    end_t = 0.1
    create_transformed_matrix(legacy_run / "Visualization", output, legacy_run / "Mesh" / "mesh.h5", "case", 0.0,
                              end_t, "v", 1, 2, stride)
    x = np.load(output / "v_x.npz")["component"]
    steps = [i for i in range(round(end_t / DT) - 2) if i % stride == 0]
    assert x.shape == (len(_coords(legacy_run)), len(steps))
    expected = np.stack([signal("v", _coords(legacy_run), (i + 1) * DT)[:, 0] for i in steps], axis=1)
    np.testing.assert_allclose(x, expected, rtol=1e-14, atol=0)


def test_transformed_matrix_raises_instead_of_caching_zeros(legacy_run, tmp_path):
    """A failure while reading the steps (here a mesh with fewer nodes than the data) propagates, and nothing is
    cached."""
    small_mesh = tmp_path / "small_mesh.h5"
    with h5py.File(legacy_run / "Mesh" / "mesh.h5") as f, h5py.File(small_mesh, "w") as g:
        keep = np.all(f["domains/topology"][:] < 300, axis=1)
        g["domains/topology"] = f["domains/topology"][:][keep]
        g["domains/values"] = f["domains/values"][:][keep]
    output = tmp_path / "npz"
    with pytest.raises(ValueError):
        create_transformed_matrix(legacy_run / "Visualization", output, small_mesh, "case", 0.0, 0.1, "v", 1, 2)
    assert not list(output.glob("*.npz"))
