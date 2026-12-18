# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""The cases of ``tests/fenicsx/test_hemodynamic_indices_regression.py`` on the legacy (v1.1) vasp-compute-hemo,
which they fail: it averages the samples with equal weights instead of the trapezoidal rule, adds |tau_0| / dt to
TWSSG for its first step, and gives NaN for OSI where there is no WSS (and then fails its own OSI check). The
cases are strict xfails, so that the differences are shown and stay pinned.

The velocity u = (g(t) (z - z^2 / 2), 0, 0) on a unit cube has the WSS (mu g(t), 0, 0) on the wall z = 0. The
legacy tool gets it only away from the wall's edges: its projection into DG1 on the volume mixes in the traction of
the neighbouring faces there. The indices are compared on the dofs where its WSS is exact, so that the xfails come
from the index definitions alone.
"""
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dolfin import (BoundaryMesh, Expression, Function, FunctionSpace, HDF5File, MPI, UnitCubeMesh,
                    VectorFunctionSpace, XDMFFile, refine)

from vasp.postprocessing.postprocessing_fenics.compute_hemodynamics import compute_hemodyanamics

MU = 3.5e-3
# As in the FEniCSx test: g at the sample times, and the indices in units of mu (TAWSS, TWSSG) or 1 / mu
CASES: dict[str, dict[str, Any]] = {
    "linear": dict(times=[0.0, 0.1, 0.25, 0.3, 0.6], g=lambda t: 1 + t,
                   TAWSS=1.3, OSI=0.0, RRT=1 / 1.3, ECAP=0.0, TWSSG=1.0),
    "constant": dict(times=[0.0, 0.1, 0.2, 0.3], g=lambda t: 2.0 + 0 * t,
                     TAWSS=2.0, OSI=0.0, RRT=0.5, ECAP=0.0, TWSSG=0.0),
    "zero": dict(times=[0.0, 0.1, 0.2], g=lambda t: 0 * t,
                 TAWSS=0.0, OSI=0.0, RRT=0.0, ECAP=0.0, TWSSG=0.0),
    "reversing": dict(times=[0.0, 0.1, 0.3, 0.5, 0.8], g=lambda t: t - 0.3,
                      TAWSS=0.2125, OSI=0.5 * (1 - 0.1 / 0.2125), RRT=10.0,
                      ECAP=0.5 * (1 - 0.1 / 0.2125) / 0.2125, TWSSG=1.0),
}
SCALE = {"TAWSS": MU, "OSI": 1.0, "RRT": 1 / MU, "ECAP": 1 / MU, "TWSSG": MU}


def write_legacy_run(folder: Path, times, g):
    """The input of the legacy tool: the fluid mesh, its refinement, and the velocity as P1 on the refined mesh
    (as vasp-create-hdf5 writes it for save_deg = 2), at ``times``."""
    comm = MPI.comm_world
    (folder / "Mesh").mkdir(parents=True)
    (folder / "Visualization_separate_domain").mkdir()
    mesh = UnitCubeMesh(2, 2, 2)
    refined = refine(mesh)
    for m, name in ((mesh, "mesh_fluid.h5"), (refined, "mesh_refined_fluid.h5")):
        with HDF5File(comm, str(folder / "Mesh" / name), "w") as f:
            f.write(m, "mesh")
    u = Function(VectorFunctionSpace(refined, "CG", 1))
    with HDF5File(comm, str(folder / "Visualization_separate_domain" / "u.h5"), "w") as f:
        for t in times:
            u.interpolate(Expression(("g * (x[2] - x[2] * x[2] / 2)", "0", "0"), g=float(g(t)), degree=2))
            f.write(u, "/velocity", t)
    return mesh


def run_legacy(folder: Path, case: str) -> dict:
    """Run the legacy tool on ``case``. Returns its WSS (steps, dofs, 3) and indices (dofs) at the DG1 dofs of the
    wall triangles, and the error it raised, if any."""
    c = CASES[case]
    mesh = write_legacy_run(folder, c["times"], c["g"])
    try:
        compute_hemodyanamics(folder / "Visualization_separate_domain", folder / "Mesh" / "mesh.h5", MU)
        error = None
    except AssertionError as e:
        if not str(e).startswith("OSI "):  # its own OSI check, after the indices are written
            raise
        error = e

    boundary = BoundaryMesh(mesh, "exterior")
    V, Vv = FunctionSpace(boundary, "DG", 1), VectorFunctionSpace(boundary, "DG", 1)
    wall = [k for k in range(boundary.num_cells())
            if np.allclose(boundary.coordinates()[boundary.cells()[k]][:, 2], 0.0)]
    dofs = np.concatenate([V.dofmap().cell_dofs(k) for k in wall])
    vector_dofs = np.column_stack([np.concatenate([Vv.sub(i).dofmap().cell_dofs(k) for k in wall])
                                   for i in range(3)])
    folder = folder / "Hemodynamic_indices"
    wss = []
    tau = Function(Vv)
    with XDMFFile(MPI.comm_world, str(folder / "WSS.xdmf")) as f:
        for k in range(len(c["times"])):
            f.read_checkpoint(tau, "WSS", k)
            wss.append(tau.vector().get_local()[vector_dofs])
    indices = {}
    for name in SCALE:
        index = Function(V)
        with XDMFFile(MPI.comm_world, str(folder / f"{name}.xdmf")) as f:
            f.read_checkpoint(index, name, 0)
        indices[name] = index.vector().get_local()[dofs]
    return dict(wss=np.array(wss), indices=indices, error=error)


@pytest.fixture(scope="module")
def legacy(tmp_path_factory):
    runs: dict = {}

    def get(case: str) -> dict:
        if case not in runs:
            runs[case] = run_legacy(tmp_path_factory.mktemp(case), case)
        return runs[case]
    return get


def exact_dofs(case: str, run: dict):
    """The wall dofs where the legacy WSS is (mu g, 0, 0) at every step."""
    c = CASES[case]
    expected = np.array([[MU * c["g"](t), 0, 0] for t in c["times"]])[:, None, :]
    return np.all(np.isclose(run["wss"], expected, rtol=1e-8, atol=1e-12), axis=(0, 2))


@pytest.mark.parametrize("case", CASES)
def test_wss_v11(case, legacy):
    """The legacy run completes (but for its OSI check, in the zero case only) and its WSS is exact on part of
    the wall, where the indices are then compared. This guards the xfails below against a run that fails for
    another reason."""
    run = legacy(case)
    assert (run["error"] is not None) == (case == "zero")
    exact = exact_dofs(case, run)
    assert np.count_nonzero(exact) >= 6


def test_zero_wss_osi_v11(legacy):
    """The reason the zero case fails: OSI is 0 / 0, NaN, where there is no WSS."""
    run = legacy("zero")
    assert np.all(np.isnan(run["indices"]["OSI"][exact_dofs("zero", run)]))


@pytest.mark.parametrize("case", [pytest.param(case, marks=pytest.mark.xfail(strict=True, raises=AssertionError))
                                  for case in CASES])
def test_indices_v11(case, legacy):
    run = legacy(case)
    if run["error"] is not None:
        raise run["error"]
    exact = exact_dofs(case, run)
    for name, scale in SCALE.items():
        np.testing.assert_allclose(run["indices"][name][exact], CASES[case][name] * scale, rtol=1e-6, atol=1e-12,
                                   err_msg=name)
