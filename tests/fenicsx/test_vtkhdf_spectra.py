# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Tests of the vaspx spectral tools, on a run of sine waves written by io4dolfinx on the cylinder mesh. The tools
themselves only use h5py; dolfinx writes the data."""
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pytest
from mpi4py import MPI

from vasp.postprocessing.postprocessing_h5py import vtkhdf_spectra as vs
from vasp.postprocessing.vtkhdf import VTKHDFFile, select_steps, time_series

matplotlib.use("Agg")

DT = 0.001
NUM_STEPS = 128
FREQUENCY = {"displacement": 150.0, "velocity": 100.0, "pressure": 200.0}
SPHERE = ["0", "0", "0", "0.0004"]


def sine(name: str, x: np.ndarray, t: float) -> np.ndarray:
    """A sine of FREQUENCY[name] Hz, with an amplitude that varies over the nodes ``x``. The displacement is
    small, so that the wall the WSS is computed on stays close to the mesh."""
    scale = 1e-6 if name == "displacement" else 1.0
    wave = scale * (1 + 1e3 * np.abs(x[:, :1])) * np.sin(2 * np.pi * FREQUENCY[name] * t)
    return wave if name == "pressure" else wave * np.array([1.0, 0.5, 0.25])


@pytest.fixture(scope="session")
def sine_run(cylinder_run, tmp_path_factory) -> Path:
    """A run folder on the mesh and tags of ``cylinder_run``, with sine waves at NUM_STEPS steps."""
    import dolfinx
    import io4dolfinx
    import scifem.mesh

    comm = MPI.COMM_WORLD
    folder = Path(comm.bcast(str(tmp_path_factory.mktemp("sine_run")), root=0))
    source = cylinder_run / "fsi.vtkhdf"
    mesh = io4dolfinx.read_mesh(source, comm, backend="vtkhdf", time=0.001)
    tags = {name: io4dolfinx.read_meshtags(source, mesh, name, backend="vtkhdf") for name in ("domains", "boundaries")}
    if comm.rank == 0:
        shutil.copy(cylinder_run / "parameters.json", folder)
    comm.barrier()
    path = folder / "fsi.vtkhdf"
    io4dolfinx.write_mesh(path, mesh, time=DT, backend="vtkhdf")
    for name, meshtags in tags.items():
        io4dolfinx.write_meshtags(path, mesh, meshtags, meshtag_name=name, backend="vtkhdf")
    functions = [dolfinx.fem.Function(scifem.mesh.create_geometry_function_space(mesh, 1 if name == "pressure" else 3),
                                      name=name) for name in FREQUENCY]
    for k in range(NUM_STEPS):
        t = (k + 1) * DT
        for f in functions:
            f.x.array[:] = sine(f.name, mesh.geometry.x, t).ravel()
            io4dolfinx.write_point_data(path, f, time=t, mode=io4dolfinx.FileMode.append, backend_args=None,
                                        backend="vtkhdf")
    comm.barrier()
    return folder


@pytest.fixture
def output(shared_tmp_path) -> Path:
    """An output folder of each rank's own, as every rank runs the serial tools."""
    return shared_tmp_path / f"rank{MPI.COMM_WORLD.rank}"


def _peak(csv: Path) -> float:
    freqs, log_psd = np.loadtxt(csv, delimiter=",").T
    return abs(freqs[np.argmax(log_psd)])


def test_imports_no_dolfinx():
    code = ("import sys; import vasp.postprocessing.postprocessing_h5py.vtkhdf_spectra; "
            "assert not {'dolfinx', 'io4dolfinx', 'ufl'} & set(sys.modules), sys.modules.keys()")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("quantity, name", [("v", "velocity"), ("p", "pressure"), ("d", "displacement")])
def test_spectrum_peaks_at_the_frequency(sine_run, output, quantity, name):
    sphere = SPHERE if quantity != "d" else ["0", "0", "0", "0.001"]
    vs.main_spectrum(["--folder", str(sine_run), "--output", str(output), "-q", quantity, "--fsi-region", *sphere,
                      "--n-samples", "20"])
    component = "mag" if quantity == "p" else "all"
    csv = output / "spectrograms" / f"{quantity}_{component}_n_samples_20_psd_no_filter_{sine_run.name}.csv"
    assert abs(_peak(csv) - FREQUENCY[name]) <= 1 / (NUM_STEPS * DT)


def test_spectrograms_share_the_samples(sine_run, output):
    """The spectrograms reuse the spectrum's samples, which are fluid nodes in the sphere; other options choose
    new ones."""
    options = ["--folder", str(sine_run), "--output", str(output), "--fsi-region", *SPHERE, "--n-samples", "20"]
    vs.main_spectrum(options)
    samples = output / "spectral_samples_fluid.npz"
    coords = np.load(samples)["coords"]
    vs.main_spectrograms(options + ["-q", "p"])
    np.testing.assert_array_equal(np.load(samples)["coords"], coords)
    assert len(list((output / "spectrograms").glob("p_mag_n_samples_20_*_spectrogram.csv"))) == 1

    path = sine_run / "fsi.vtkhdf"
    with VTKHDFFile(path) as f:
        points = f.points()
    fluid = points[vs.cell_tag_nodes(path, [1])]
    in_sphere = fluid[np.linalg.norm(fluid, axis=1) < 0.0004]
    assert len(np.unique(coords, axis=0)) == 20
    assert all(np.any(np.all(in_sphere == c, axis=1)) for c in coords)

    vs.main_spectrum(options[:-1] + ["10"])
    assert len(np.load(samples)["coords"]) == 10


def test_interface_and_point_list(sine_run, output):
    path = sine_run / "fsi.vtkhdf"
    with VTKHDFFile(path) as f:
        points = f.points()
    interface = points[np.intersect1d(vs.cell_tag_nodes(path, [1]), vs.cell_tag_nodes(path, [2]))]
    coords = vs.load_or_choose_samples(
        output / "interface.npz", {}, lambda: vs.choose_samples(
            vs.candidate_points(path, "interface", "domain", None, [1], [2]), "RandomPoint", 5, 0))
    assert all(np.any(np.all(interface == c, axis=1)) for c in coords)

    data = vs.spectral_data([path], output / "points.npz", "v", "x", fluid_tags=[1], solid_tags=[2],
                            sampling_method="PointList", points=[0, 0, 0, 1e-4, 0, 0])
    assert data.df.shape == (2, NUM_STEPS)
    x0 = points[np.argmin(np.linalg.norm(points, axis=1))]
    np.testing.assert_allclose(data.df.iloc[0], [sine("velocity", x0[None], (k + 1) * DT)[0, 0]
                                                 for k in range(NUM_STEPS)], rtol=1e-12, atol=1e-15)


def test_samples_do_not_depend_on_the_partition(sine_run, output, permute_points):
    """A seed draws the same points of a mesh written on another number of ranks, with its points in another
    order."""
    source = sine_run / "fsi.vtkhdf"
    output.mkdir(parents=True)
    permuted = output / "permuted.vtkhdf"
    perm = permute_points(source, permuted)
    # The domains share the mesh's points: renumber their connectivity too, from the source's (the same if
    # permute_points already does)
    with h5py.File(source, "r") as f:
        connectivity = f["VTKHDF/mesh_domains/Connectivity"][:]
    with h5py.File(permuted, "r+") as f:
        f["VTKHDF/mesh_domains/Connectivity"][:] = np.argsort(perm)[connectivity]
    with VTKHDFFile(source) as f, VTKHDFFile(permuted) as g:
        assert not np.array_equal(f.points(), g.points())
    for points_set in ("fluid", "solid", "interface"):
        chosen = [vs.choose_samples(vs.candidate_points(path, points_set, "domain", None, [1], [2]), "RandomPoint",
                                    30, 0) for path in (source, permuted)]
        np.testing.assert_array_equal(*chosen)


def test_point_list_ignores_the_region(sine_run, output, caplog):
    """PointList snaps each point to the nearest node of the domain, whatever the sampling region, with no
    --fsi-region, and warns about a point far outside it."""
    caplog.set_level(logging.INFO)
    vs.main_spectrum(["--folder", str(sine_run), "--output", str(output), "-q", "p", "--sampling-method",
                      "PointList", "--points", "0", "0", "0"])
    assert len(list((output / "spectrograms").glob("p_mag_points_1_psd_*.csv"))) == 1
    assert any("sampled at" in r.message for r in caplog.records)
    assert not any("outside the domain" in r.message for r in caplog.records)
    path = sine_run / "fsi.vtkhdf"
    with VTKHDFFile(path) as f:
        points = f.points()
    fluid = points[vs.cell_tag_nodes(path, [1])]
    far = [1.0, 0.0, 0.0]
    caplog.clear()
    data = vs.spectral_data([path], output / "far.npz", "p", sampling_region="sphere", fsi_region=[0, 0, 0, 1e-9],
                            sampling_method="PointList", points=far)
    assert data.df.shape == (1, NUM_STEPS)
    assert any("outside the domain" in r.message for r in caplog.records if r.levelname == "WARNING")
    nearest = fluid[np.argmin(np.linalg.norm(fluid - far, axis=1))]
    np.testing.assert_array_equal(np.load(output / "far.npz")["coords"], [nearest])


def test_restarted_run_reads_as_one(sine_run, output, permute_points):
    """A run restarted on another number of ranks, as two files with the points in other orders, gives the
    matrix of its parts."""
    source = sine_run / "fsi.vtkhdf"
    output.mkdir(parents=True)
    later, later_permuted = output / "later.vtkhdf", output / "later_permuted.vtkhdf"
    shutil.copy(source, later)
    with h5py.File(later, "r+") as f:
        f["VTKHDF/Steps/Values"][:] += NUM_STEPS * DT
    permute_points(later, later_permuted)

    coords = vs.choose_samples(vs.candidate_points(source, "fluid", "domain", None, [1], [2]), "RandomPoint", 30, 0)
    files = [VTKHDFFile(p) for p in (source, later_permuted, later)]
    restarted = vs.read_samples(files[:2], time_series(files[:2]), coords, "velocity")
    first = vs.read_samples(files[:1], time_series(files[:1]), coords, "velocity")
    second = vs.read_samples(files[2:], time_series(files[2:]), coords, "velocity")
    np.testing.assert_array_equal(restarted, np.concatenate([first, second], axis=1))
    assert restarted.shape == (30, 2 * NUM_STEPS, 3)

    # Through the tool, with a time window across the two files
    data = vs.spectral_data([source, later_permuted], output / "samples.npz", "v", "x", start=0.1, end=0.2,
                            sampling_region="domain", fluid_tags=[1], solid_tags=[2], n_samples=30)
    steps = select_steps(time_series(files[:2]), 0.1, 0.2)
    assert data.df.shape == (30, len(steps)) and {s.file for s in steps} == {0, 1}
    assert data.start_t == pytest.approx(steps[0].time) and data.end_t == pytest.approx(0.2 + DT)
    for f in files:
        f.close()


def test_uneven_steps_are_refused(sine_run, output):
    with VTKHDFFile(sine_run / "fsi.vtkhdf") as f:
        steps = time_series([f])
    with pytest.raises(ValueError, match="equally spaced"):
        vs.sampling_window(steps[:3] + steps[4:])


def test_wss_spectrum(sine_run, output):
    """The WSS of vaspx-compute-hemo oscillates with the velocity."""
    from vasp.postprocessing.postprocessing_fenicsx.compute_hemodynamics import main as compute_hemo

    hemo = sine_run.parent / "hemo"
    compute_hemo(["--folder", str(sine_run), "--output", str(hemo)])
    options = ["--folder", str(sine_run), "--output", str(output), "-q", "wss", "--wss-input",
               str(hemo / "wss.vtkhdf"), "--fsi-region", "0", "0", "0", "0.001", "--n-samples", "20"]
    vs.main_spectrum(options)
    samples = np.load(output / "spectral_samples_wall.npz")["coords"]
    with VTKHDFFile(hemo / "wss.vtkhdf") as f:
        midpoints = vs.cell_midpoints(f)
    assert all(np.any(np.all(midpoints == c, axis=1)) for c in samples)
    # The magnitude by default, as in the legacy tool; the magnitude of a sine oscillates at twice its frequency
    csv = output / "spectrograms" / f"wss_mag_n_samples_20_psd_no_filter_{sine_run.name}.csv"
    assert abs(_peak(csv) - 2 * FREQUENCY["velocity"]) <= 1 / (NUM_STEPS * DT)
    # A component when asked for
    vs.main_spectrum(options + ["--component", "x"])
    csv = output / "spectrograms" / f"wss_x_n_samples_20_psd_no_filter_{sine_run.name}.csv"
    assert abs(_peak(csv) - FREQUENCY["velocity"]) <= 1 / (NUM_STEPS * DT)
