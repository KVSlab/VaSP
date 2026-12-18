# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Tests of the legacy spectral tools (``postprocessing_h5py``) on a synthetic turtleFSI run folder: the cylinder
mesh with sine waves of known frequency as velocity, displacement and pressure."""
import glob
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

import h5py
import matplotlib
import numpy as np
import pandas as pd
import pytest

from vasp.postprocessing.postprocessing_common import get_domain_ids, output_file_lists
from vasp.postprocessing.postprocessing_h5py.postprocessing_h5py_common import create_transformed_matrix, \
    cache_matches, create_xdmf_file, get_sampling_constants, get_wss_coords, matrix_times, read_npz_rows
from vasp.postprocessing.postprocessing_h5py import create_spectrograms_chromagrams, create_spectrum, spectrograms
from vasp.postprocessing.postprocessing_h5py.spectrograms import butter_bandpass, butter_bandpass_filter, \
    filter_time_data, find_points_in_sphere, get_psd, get_spectrogram, read_spectrogram_data, shift_bit_length

matplotlib.use("Agg")

MESH = Path(__file__).parent / "test_data" / "cylinder" / "cylinder.h5"
DT = 0.001
NUM_STEPS = 256
FREQUENCY = {"v": 100.0, "d": 150.0, "p": 200.0, "wss": 250.0}
NUM_WSS_STEPS = 120


def signal(quantity: str, coords: np.ndarray, t: float) -> np.ndarray:
    """Point values at time ``t``: a sine of FREQUENCY[quantity] Hz, with a node-dependent amplitude."""
    amplitude = 1 + 1e3 * np.abs(coords[:, :1])
    wave = amplitude * np.sin(2 * np.pi * FREQUENCY[quantity] * t)
    return wave if quantity == "p" else wave * np.array([1.0, 0.5, 0.25])


def write_legacy_run(folder: Path, num_steps: int = NUM_STEPS, save_step: int = 1) -> Path:
    """A turtleFSI results folder with save_deg=1 and time step DT, saving ``num_steps`` steps, every ``save_step``-th
    from t=save_step*DT."""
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
                f[f"VisualisationVector/{k}"] = signal(quantity, coords, (k + 1) * save_step * DT)
        create_xdmf_file(num_steps, save_step * DT, save_step * DT, len(topology), len(coords),
                         "Scalar" if quantity == "p" else "Vector", name, folder / "Visualization")
    parameters = {"dt": DT, "T": num_steps * save_step * DT, "save_deg": 1, "save_step": save_step, "dx_f_id": 1,
                  "dx_s_id": 2, "fsi_region": [0.0, 0.0, 0.0, 0.0004]}
    (folder / "Checkpoint" / "default_variables.json").write_text(json.dumps(parameters))
    return folder


@pytest.fixture
def legacy_run(tmp_path: Path) -> Path:
    return write_legacy_run(tmp_path / "case" / "results")


def is_compressed(npz: Path) -> bool:
    """Whether np.savez_compressed wrote the npz file rather than np.savez.

    An npz file is a zip archive of .npy files, and zip records for each file whether it was compressed.
    """
    with zipfile.ZipFile(npz) as archive:
        return any(entry.compress_type != zipfile.ZIP_STORED for entry in archive.infolist())


def _coords(folder: Path) -> np.ndarray:
    with h5py.File(folder / "Mesh" / "mesh.h5") as f:
        return f["mesh/coordinates"][:]


@pytest.mark.parametrize("start_t, end_t, stride, num_columns",
                         [(0.0, 0.1, 1, 100), (0.0, 0.1, 3, 34), (0.05, 0.25, 1, 201)])
def test_transformed_matrix_has_a_column_per_step(legacy_run, tmp_path, start_t, end_t, stride, num_columns):
    """A column for every stride-th saved step in [start_t, end_t], both ends included, none left as zeros,
    holding the saved values, with the time of each column."""
    output = tmp_path / "npz"
    create_transformed_matrix(legacy_run / "Visualization", output, legacy_run / "Mesh" / "mesh.h5", "case", start_t,
                              end_t, "v", 1, 2, stride)
    x = np.load(output / "v_x.npz")["component"]
    times = DT * np.arange(max(round(start_t / DT), 1), round(end_t / DT) + 1)[::stride]  # the first step is at DT
    assert x.shape == (len(_coords(legacy_run)), len(times)) and len(times) == num_columns
    np.testing.assert_allclose(np.load(output / "v_x.npz")["times"], times, rtol=1e-12)
    expected = np.stack([signal("v", _coords(legacy_run), t)[:, 0] for t in times], axis=1)
    np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-12)
    # The sample rate is that of the columns
    df = read_npz_rows(output / "v_x.npz", np.arange(3))
    assert get_sampling_constants(df, start_t, end_t)[2] == pytest.approx(1 / (stride * DT))
    # The cache is written uncompressed, with np.savez: zlib took most of the time, for little gain on simulation data
    assert not is_compressed(output / "v_x.npz")
    np.savez_compressed(tmp_path / "compressed.npz", component=x)
    assert is_compressed(tmp_path / "compressed.npz")


def test_transformed_matrix_raises_instead_of_caching_zeros(legacy_run, tmp_path):
    """A failure while reading the steps (here a truncated step) propagates, and nothing is cached."""
    with h5py.File(legacy_run / "Visualization" / "velocity.h5", "r+") as f:
        truncated = f["VisualisationVector/5"][:100]
        del f["VisualisationVector/5"]
        f["VisualisationVector/5"] = truncated
    output = tmp_path / "npz"
    with pytest.raises(IndexError):
        create_transformed_matrix(legacy_run / "Visualization", output, legacy_run / "Mesh" / "mesh.h5", "case", 0.0,
                                  0.1, "v", 1, 2)
    assert not list(output.glob("*.npz"))


def test_transformed_matrix_sorts_the_ids(legacy_run, tmp_path):
    """Unsorted ids with repeats give a cache of the sorted unique ids, from which any of them can be read."""
    mesh = legacy_run / "Mesh" / "mesh.h5"
    create_transformed_matrix(legacy_run / "Visualization", tmp_path / "full", mesh, "case", 0.0, 0.1, "v", 1, 2)
    ids = np.array([40, 3, 17, 3, 25])
    create_transformed_matrix(legacy_run / "Visualization", tmp_path / "some", mesh, "case", 0.0, 0.1, "v", 1, 2,
                              ids=ids)
    np.testing.assert_array_equal(np.load(tmp_path / "some" / "v_x.npz")["ids"], [3, 17, 25, 40])
    df = read_npz_rows(tmp_path / "some" / "v_x.npz", ids)
    np.testing.assert_array_equal(df.index, ids)
    np.testing.assert_array_equal(df.to_numpy(), np.load(tmp_path / "full" / "v_x.npz")["component"][ids])


def wss_magnitude(coords: np.ndarray, t: float) -> np.ndarray:
    """|WSS| of write_wss: linear in space, so exact at the vertices in DG1, with an offset to keep its sign."""
    return (2 + np.sin(2 * np.pi * FREQUENCY["wss"] * t)) * np.hypot(1 + 1e3 * coords[:, 0], np.hypot(0.5, 0.25))


def write_wss(folder: Path, num_steps: int) -> None:
    """Hemodynamic_indices/WSS.xdmf as vasp-compute-hemo writes it: a DG1 vector on the fluid mesh's boundary."""
    dolfin = pytest.importorskip("dolfin")
    mesh = dolfin.Mesh()
    with dolfin.HDF5File(dolfin.MPI.comm_world, str(folder / "Mesh" / "mesh.h5"), "r") as f:
        f.read(mesh, "mesh", False)
        domains = dolfin.MeshFunction("size_t", mesh, mesh.topology().dim())
        f.read(domains, "domains")
    wall = dolfin.BoundaryMesh(dolfin.SubMesh(mesh, domains, 1), "exterior")
    shape = "(2 + sin(2*pi*f*t))"
    tau = dolfin.Expression((f"{shape}*(1 + 1e3*x[0])", f"{shape}*0.5", f"{shape}*0.25"), f=FREQUENCY["wss"], t=0.0,
                            degree=1)
    function = dolfin.Function(dolfin.VectorFunctionSpace(wall, "DG", 1))
    function.rename("WSS", "WSS")
    with dolfin.XDMFFile(dolfin.MPI.comm_world, str(folder / "Hemodynamic_indices" / "WSS.xdmf")) as xdmf:
        for k in range(num_steps):
            tau.t = (k + 1) * DT
            function.interpolate(tau)
            xdmf.write_checkpoint(function, "WSS", tau.t, dolfin.XDMFFile.Encoding.HDF5, append=k > 0)


@pytest.fixture
def wss_run(legacy_run: Path) -> Path:
    write_wss(legacy_run, NUM_WSS_STEPS)
    return legacy_run


def test_wss_matrix_holds_the_magnitude_at_the_wall_vertices(wss_run, tmp_path):
    """The cache of vasp-compute-hemo's DG1 WSS holds |WSS| at each wall vertex, by default at every one, and at
    every step of the time window, the file's last step included."""
    hemo = wss_run / "Hemodynamic_indices"
    coords = get_wss_coords(hemo)
    create_transformed_matrix(hemo, tmp_path, wss_run / "Mesh" / "mesh.h5", "case", 0.0, 1.0, "wss", 1, 2)
    with np.load(tmp_path / "wss_mag.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], np.arange(len(coords)))
        steps = np.arange(NUM_WSS_STEPS)
        expected = np.stack([wss_magnitude(coords, (k + 1) * DT) for k in steps], axis=1)
        np.testing.assert_allclose(cache["component"], expected, rtol=1e-12)


def peak_frequency(csv: Path) -> float:
    """The frequency of the peak of a spectrum csv, between its bins: a parabola through the log PSD at the highest
    bin and its neighbours. A sample rate off by 1% moves it by 1% of the frequency, a fraction of a bin."""
    freqs, log_psd = np.loadtxt(csv, delimiter=",").T
    k = np.argmax(log_psd)
    left, top, right = log_psd[k - 1:k + 2]
    return freqs[k] + 0.5 * (left - right) / (left - 2 * top + right) * (freqs[1] - freqs[0])


def test_create_spectrum_of_wss_peaks_at_the_frequency(wss_run, monkeypatch):
    _run_tool(monkeypatch, create_spectrum.main, wss_run, "-q", "wss", "--end-time", "0.1", "--fsi-region", "0", "0",
              "0", "0.0006")
    csv, = (wss_run / "Spectrograms").glob("wss_*psd*.csv")
    assert peak_frequency(csv) == pytest.approx(FREQUENCY["wss"], abs=0.1)
    # The wall vertices in a box; the volume mesh's domains are not read
    monkeypatch.setattr(spectrograms, "get_domain_ids", None)
    _, df, *_ = _sample(wss_run, quantity="wss", component="mag", sampling_region="box", n_samples=10,
                        fsi_region=[-4e-4, 4e-4, -4e-4, 4e-4, -6e-4, 6e-4])
    coords = get_wss_coords(wss_run / "Hemodynamic_indices")[df.index]
    assert len(df) == 10 and np.all(np.abs(coords) < [4e-4, 4e-4, 6e-4])
    # Only the wall vertices in the sphere are sampled, and the volume mesh's domains say nothing about the wall
    with pytest.raises(ValueError, match="sphere or a box"):
        _sample(wss_run, quantity="wss", component="mag", sampling_region="domain")


def _sample(folder: Path, **kwargs):
    options: dict[str, Any] = dict(
        save_deg=1, stride=1, start_t=0.0, end_t=0.1, n_samples=20, sampling_region="sphere",
        fluid_sampling_domain_id=1, solid_sampling_domain_id=2, fsi_region=[0.0, 0.0, 0.0, 0.0004], quantity="v",
        interface_only=False, component="x", point_ids=[], fluid_domain_id=1, solid_domain_id=2)
    options.update(kwargs)
    return read_spectrogram_data(folder, folder / "Mesh" / "mesh.h5", **options)


def test_random_sampling_is_seeded_and_without_replacement(legacy_run):
    fluid_ids, _, _ = get_domain_ids(legacy_run / "Mesh" / "mesh.h5", 1, 2)
    region = np.intersect1d(fluid_ids, find_points_in_sphere(np.zeros(3), 0.0004, _coords(legacy_run)))
    samples = _sample(legacy_run)[1].index.to_numpy()
    assert len(np.unique(samples)) == len(samples) == 20
    assert np.all(np.isin(samples, region))
    np.testing.assert_array_equal(_sample(legacy_run)[1].index, samples)
    assert not np.array_equal(_sample(legacy_run, seed=1)[1].index, samples)
    # More samples than nodes: every node once
    every = _sample(legacy_run, n_samples=10 * len(region))[1].index.to_numpy()
    np.testing.assert_array_equal(np.sort(every), region)


def _run_tool(monkeypatch, main, folder: Path, *options: str) -> None:
    pytest.importorskip("configargparse")
    monkeypatch.setattr(sys, "argv", ["tool", "--folder", str(folder), "--start-time", "0", "--end-time", "0.25",
                                      "--fsi-region", "0", "0", "0", "0.0004", "--n-samples", "20", *options])
    main()


def test_create_spectrum_peaks_at_the_frequency(legacy_run, monkeypatch):
    _run_tool(monkeypatch, create_spectrum.main, legacy_run, "-q", "v")
    csv = legacy_run / "Spectrograms" / f"v_all_n_samples_20_seed_0_psd_no_filter_{legacy_run.parent.name}.csv"
    assert peak_frequency(csv) == pytest.approx(FREQUENCY["v"], abs=0.1)


@pytest.mark.parametrize("stride", [1, 2])
def test_create_spectrum_with_save_step(tmp_path, monkeypatch, stride):
    """Not every step saved (save_step 2): the columns and the sample rate follow the saved times, not dt."""
    run = write_legacy_run(tmp_path / "case" / "results", num_steps=200, save_step=2)
    _, df, *_ = _sample(run, start_t=0.1, end_t=0.338, stride=stride)
    times = 2 * DT * np.arange(50, 170)[::stride]
    np.testing.assert_allclose(df.columns, times, rtol=1e-12)
    np.testing.assert_allclose(df.to_numpy(), np.stack([signal("v", _coords(run)[df.index], t)[:, 0] for t in times],
                                                       axis=1), rtol=1e-12, atol=1e-12)
    assert get_sampling_constants(df, 0.1, 0.338)[2] == pytest.approx(1 / (2 * stride * DT))
    _run_tool(monkeypatch, create_spectrum.main, run, "-q", "v", "--start-time", "0.1", "--end-time", "0.338",
              "--stride", str(stride), "--component", "x")
    csv, = (run / "Spectrograms").glob("v_x_*psd*.csv")
    assert peak_frequency(csv) == pytest.approx(FREQUENCY["v"], abs=0.1)


def test_create_spectrograms_chromagrams(legacy_run, monkeypatch):
    _run_tool(monkeypatch, create_spectrograms_chromagrams.main, legacy_run, "-q", "d", "--fsi-region", "0", "0", "0",
              "0.001")
    assert len(list((legacy_run / "Spectrograms").glob("d_all_n_samples_20_seed_0_*spectrogram.csv"))) == 1


def test_output_names_have_the_seed_and_the_number_of_samples(legacy_run, monkeypatch):
    """Runs with another seed don't overwrite each other's files, and the name has the number of nodes sampled."""
    for seed in ["0", "1"]:
        _run_tool(monkeypatch, create_spectrum.main, legacy_run, "-q", "v", "--seed", seed)
    _run_tool(monkeypatch, create_spectrum.main, legacy_run, "-q", "v", "--n-samples", "100000")
    num_nodes = len(_sample(legacy_run, n_samples=100000)[1])
    assert sorted(csv.name.split("_psd")[0] for csv in (legacy_run / "Spectrograms").glob("*.csv")) == \
        sorted(["v_all_n_samples_20_seed_0", "v_all_n_samples_20_seed_1", f"v_all_n_samples_{num_nodes}_seed_0"])


def test_spectrograms_cache_only_the_sampling_region(legacy_run, tmp_path):
    """The spectral tools cache the region's rows, in a folder of their own, and read the samples' rows from it."""
    full = tmp_path / "full"
    create_transformed_matrix(legacy_run / "Visualization", full, legacy_run / "Mesh" / "mesh.h5", "case", 0.0, 0.1,
                              "v", 1, 2)
    _, df, *_ = _sample(legacy_run)
    np.testing.assert_array_equal(df.to_numpy(), np.load(full / "v_x.npz")["component"][df.index])
    assert not (legacy_run / "npz_0.0s_to_0.1s_stride_1_save_deg_1").exists()  # what vasp-create-hi-pass-viz reads
    cache = legacy_run / "npz_0.0s_to_0.1s_stride_1_save_deg_1_region" / "v_x.npz"
    fluid_ids, _, _ = get_domain_ids(legacy_run / "Mesh" / "mesh.h5", 1, 2)
    region = np.intersect1d(fluid_ids, find_points_in_sphere(np.zeros(3), 0.0004, _coords(legacy_run)))
    np.testing.assert_array_equal(np.load(cache)["ids"], region)
    assert np.load(cache)["component"].shape[0] == len(region)

    # Another region makes the cache again
    _, df, *_ = _sample(legacy_run, fsi_region=[0.0, 0.0, 0.0, 0.0005])
    np.testing.assert_array_equal(df.to_numpy(), np.load(full / "v_x.npz")["component"][df.index])
    assert len(np.load(cache)["ids"]) > len(region)


def test_spectra_of_all_rows_at_once_match_row_by_row():
    """get_psd, get_spectrogram and filter_time_data treat the rows at once, as the row-by-row loops did."""
    from scipy.signal import periodogram, sosfiltfilt, spectrogram

    df = pd.DataFrame(np.random.default_rng(0).standard_normal((7, 300)))
    fs = 1000.0
    for scaling in ["density", "spectrum"]:
        psd, f = get_psd(df, fs, scaling=scaling)
        rows = [periodogram(row, fs=fs, window="blackmanharris", scaling=scaling) for row in df.to_numpy()]
        np.testing.assert_allclose(f, rows[0][0])
        np.testing.assert_allclose(psd, np.mean([p for _, p in rows], axis=0), rtol=1e-12)
    # One row: with the scaling asked for
    np.testing.assert_allclose(get_psd(df.iloc[:1], fs, scaling="spectrum")[0],
                               periodogram(df.iloc[0], fs=fs, window="blackmanharris", scaling="spectrum")[1])

    Pxx, freqs, bins = get_spectrogram(df, fs, 3, 0.75, "blackmanharris", 0.0, 0.3)
    nfft = shift_bit_length(300 // 3)
    rows = [spectrogram(row, fs=fs, nperseg=nfft, noverlap=int(0.75 * nfft), nfft=2 * nfft, window="blackmanharris",
                        scaling="spectrum") for row in df.to_numpy()]
    np.testing.assert_allclose(Pxx, np.mean([p for _, _, p in rows], axis=0), rtol=1e-12)

    filtered = filter_time_data(df, fs)
    sos = butter_bandpass(25.0, 15000.0, fs, order=6, btype="highpass", output="sos")
    np.testing.assert_allclose(filtered.to_numpy(), [sosfiltfilt(sos, row) for row in df.to_numpy()], rtol=1e-12)
    assert filtered.index.equals(df.index)


@pytest.mark.parametrize("fs", [1e3, 2e4, 4e4, 1e5])
def test_high_pass_filter_at_high_sampling_rates(fs):
    """filter_time_data's 25 Hz high-pass keeps 200 Hz and removes an offset and 2 Hz, also at sampling rates where
    the transfer function's coefficients are inaccurate (20 kHz) or unstable (40 kHz)."""
    t = np.arange(round(0.5 * fs)) / fs
    tone = np.sin(2 * np.pi * 200 * t)
    df = pd.DataFrame(np.stack([tone + 1, tone + np.sin(2 * np.pi * 2 * t)]), columns=t)
    filtered = filter_time_data(df, fs, lowcut=25.0)
    assert filtered.columns.equals(df.columns)
    middle = slice(len(t) // 4, 3 * len(t) // 4)
    np.testing.assert_allclose(filtered.to_numpy()[:, middle], np.stack([tone, tone])[:, middle], atol=5e-3)
    # The band-pass of vasp-create-hi-pass-viz
    for row in df.to_numpy():
        np.testing.assert_allclose(butter_bandpass_filter(row, lowcut=25.0, highcut=400.0, fs=fs)[middle],
                                   tone[middle], atol=5e-3)


def test_pressure_with_the_default_component(legacy_run, monkeypatch):
    """Pressure is a scalar: the default --component all gives its spectrum."""
    _run_tool(monkeypatch, create_spectrum.main, legacy_run, "-q", "p")
    csv = legacy_run / "Spectrograms" / f"p_mag_n_samples_20_seed_0_psd_no_filter_{legacy_run.parent.name}.csv"
    assert peak_frequency(csv) == pytest.approx(FREQUENCY["p"], abs=0.1)
    with pytest.raises(ValueError, match="no component"):
        _sample(legacy_run, quantity="p", component="x")


def test_hi_pass_viz_remakes_a_stale_cache(legacy_run, monkeypatch, caplog):
    """vasp-create-hi-pass-viz makes its matrix again if the cached one is not of the selected steps, here one of an
    older release with a trailing column of zeros, and filters the velocity at the rate of the saved steps."""
    pytest.importorskip("configargparse")
    from vasp.postprocessing.postprocessing_h5py import create_hi_pass_viz

    cache = legacy_run / "npz_0.0s_to_0.25s_stride_1_save_deg_1"
    cache.mkdir()
    stale = np.ones((len(_coords(legacy_run)), 249))
    stale[:, -1] = 0
    np.savez(cache / "v_mag.npz", component=stale)
    monkeypatch.setattr(sys, "argv", ["vasp-create-hi-pass-viz", "--folder", str(legacy_run), "--start-time", "0",
                                      "--end-time", "0.25", "-q", "v", "--bands", "25", "1000"])
    with caplog.at_level("INFO"):
        create_hi_pass_viz.main()
    assert "making it again" in caplog.text
    times = DT * np.arange(1, 251)
    with np.load(cache / "v_mag.npz") as data:
        np.testing.assert_allclose(data["times"], times, rtol=1e-12)
        assert data["component"].shape == (len(_coords(legacy_run)), len(times))

    # The 100 Hz velocity is in the band: away from the ends, the filter keeps it
    with h5py.File(legacy_run / "Visualization_hi_pass" / "velocity_25_to_1000.h5") as f:
        filtered = np.stack([f[f"VisualisationVector/{k}"][:] for k in range(len(times))], axis=-1)
    expected = np.stack([signal("v", _coords(legacy_run), t) for t in times], axis=-1)
    middle = slice(50, 200)
    assert np.abs(filtered[..., middle] - expected[..., middle]).max() < 5e-2 * np.abs(expected).max()
    _, xdmf_times, _ = output_file_lists(legacy_run / "Visualization_hi_pass" / "velocity_25_to_1000.xdmf")
    np.testing.assert_allclose(xdmf_times, times, rtol=1e-12)

    # A matching cache is used as it is
    caplog.clear()
    with caplog.at_level("INFO"):
        create_hi_pass_viz.main()
    assert "already exists" in caplog.text and "making it again" not in caplog.text


def test_hi_pass_viz_multiband_with_amplitude(legacy_run, monkeypatch):
    """A multiband filter (two band-stops, below the 500 Hz Nyquist rate of the test run) with --amplitude writes the
    amplitude; it stopped at a filter type that was never set."""
    pytest.importorskip("configargparse")
    from vasp.postprocessing.postprocessing_h5py import create_hi_pass_viz

    monkeypatch.setattr(sys, "argv", ["vasp-create-hi-pass-viz", "--folder", str(legacy_run), "--start-time", "0",
                                      "--end-time", "0.25", "-q", "v", "--bands", "40", "60", "190", "210",
                                      "--filter-type", "multiband", "--amplitude"])
    create_hi_pass_viz.main()
    outputs = sorted(p.name for p in (legacy_run / "Visualization_hi_pass").glob("*amplitude*.h5"))
    assert outputs, "no amplitude written"


@pytest.mark.parametrize("sampling_region, fsi_region", [("sphere", [0.0, 0.0, 0.0, 0.0006]),
                                                         ("box", [-4e-4, 4e-4, -4e-4, 4e-4, -6e-4, 6e-4])])
def test_interface_only_samples_the_interface_in_the_region(legacy_run, sampling_region, fsi_region):
    fluid_ids, solid_ids, _ = get_domain_ids(legacy_run / "Mesh" / "mesh.h5", 1, 2)
    interface = np.intersect1d(fluid_ids, solid_ids)
    _, df, *_ = _sample(legacy_run, sampling_region=sampling_region, fsi_region=fsi_region, interface_only=True,
                        n_samples=10)
    samples = df.index.to_numpy()
    assert len(samples) == 10 and np.all(np.isin(samples, interface))
    coords = _coords(legacy_run)[samples]
    if sampling_region == "sphere":
        assert np.all(np.linalg.norm(coords, axis=1) < fsi_region[3])
    else:
        assert np.all((coords > fsi_region[0::2]) & (coords < fsi_region[1::2]))


def test_point_list_has_a_cache_of_its_own(legacy_run, tmp_path):
    """PointList samples the listed nodes, from a cache of its own that leaves the region's cache as it is."""
    full = tmp_path / "full"
    create_transformed_matrix(legacy_run / "Visualization", full, legacy_run / "Mesh" / "mesh.h5", "case", 0.0, 0.1,
                              "v", 1, 2)
    _sample(legacy_run)
    region_cache = legacy_run / "npz_0.0s_to_0.1s_stride_1_save_deg_1_region" / "v_x.npz"
    region_ids = np.load(region_cache)["ids"]

    points = [40, 3, 17]
    _, df, *_ = _sample(legacy_run, sampling_method="PointList", point_ids=points)
    np.testing.assert_array_equal(df.index, points)
    np.testing.assert_array_equal(df.to_numpy(), np.load(full / "v_x.npz")["component"][points])
    points_cache = legacy_run / "npz_0.0s_to_0.1s_stride_1_save_deg_1_points" / "v_x.npz"
    np.testing.assert_array_equal(np.load(points_cache)["ids"], sorted(points))
    np.testing.assert_array_equal(np.load(region_cache)["ids"], region_ids)
    # The default --point-ids is no node
    with pytest.raises(ValueError, match="--point-ids"):
        _sample(legacy_run, sampling_method="PointList", point_ids=[-1000000])


TENSOR = np.array([[11.0, 12.0, 13.0], [21.0, 22.0, 23.0], [31.0, 32.0, 33.0]])
NUM_STRESS_STEPS = 30


def stress_shape(t: float) -> float:
    return 2 + np.sin(2 * np.pi * FREQUENCY["d"] * t)


def write_stress_strain(folder: Path, num_steps: int, reorder_dofs: bool = False) -> None:
    """StressStrain/ as vasp-compute-stress writes it: DG1 tensors and scalars, here TENSOR and 1 times
    stress_shape(t), uniform in space, numbered as vasp-compute-stress numbers them (``reorder_dofs_serial = False``,
    which groups a cell's dofs by component) unless ``reorder_dofs``. The global setting is restored afterwards, so
    that it doesn't depend on what other modules imported before set it to."""
    dolfin = pytest.importorskip("dolfin")
    previous = dolfin.parameters["reorder_dofs_serial"]
    dolfin.parameters["reorder_dofs_serial"] = reorder_dofs
    try:
        _write_stress_strain(dolfin, folder, num_steps)
    finally:
        dolfin.parameters["reorder_dofs_serial"] = previous


def _write_stress_strain(dolfin, folder: Path, num_steps: int) -> None:
    mesh = dolfin.Mesh()
    with dolfin.HDF5File(dolfin.MPI.comm_world, str(folder / "Mesh" / "mesh.h5"), "r") as f:
        f.read(mesh, "mesh", False)
    shape = "(2 + sin(2*pi*f*t))"
    tensor = dolfin.Expression(tuple(tuple(f"{c}*{shape}" for c in row) for row in TENSOR), f=FREQUENCY["d"], t=0.0,
                               degree=0)
    scalar = dolfin.Expression(shape, f=FREQUENCY["d"], t=0.0, degree=0)
    functions = {"TrueStress": (dolfin.TensorFunctionSpace(mesh, "DG", 1), tensor),
                 "GreenLagrangeStrain": (dolfin.TensorFunctionSpace(mesh, "DG", 1), tensor),
                 "MaxPrincipalStrain": (dolfin.FunctionSpace(mesh, "DG", 1), scalar)}
    (folder / "StressStrain").mkdir()
    for name, (space, expression) in functions.items():
        function = dolfin.Function(space)
        with dolfin.XDMFFile(dolfin.MPI.comm_world, str(folder / "StressStrain" / f"{name}.xdmf")) as xdmf:
            for k in range(num_steps):
                expression.t = (k + 1) * DT
                function.interpolate(expression)
                xdmf.write_checkpoint(function, name, expression.t, dolfin.XDMFFile.Encoding.HDF5, append=k > 0)


@pytest.mark.parametrize("reorder_dofs", [False, True])
@pytest.mark.parametrize("quantity", ["stress", "strain", "mps"])
def test_stress_strain_matrix_holds_every_step(legacy_run, tmp_path, quantity, reorder_dofs):
    """The matrices vasp-create-hi-pass-viz makes of vasp-compute-stress's output hold the components of each DG1
    node at every step of the window, the file's last step included, whichever way dolfin numbered the dofs (a
    reshape of the vector into rows of 9 mixed the components of vasp-compute-stress's output)."""
    write_stress_strain(legacy_run, NUM_STRESS_STEPS, reorder_dofs)
    folder = legacy_run / "StressStrain"
    _, dof_info, dof_info_amplitude = create_transformed_matrix(folder, tmp_path, legacy_run / "Mesh" / "mesh.h5",
                                                                "case", 0.0, 1.0, quantity, 1, 2)
    times = DT * np.arange(1, NUM_STRESS_STEPS + 1)
    np.testing.assert_allclose(matrix_times(folder, quantity, 0.0, 1.0), times, rtol=1e-12)
    num_cells = len(h5py.File(legacy_run / "Mesh" / "mesh.h5")["mesh/topology"])
    if quantity == "mps":
        expected = {"mag": 1.0}
    else:
        expected = {name: TENSOR[int(name[0]) - 1, int(name[1]) - 1] for name in ["11", "12", "22", "23", "33", "31"]}
        assert dof_info is not None and dof_info_amplitude is not None
    for name, value in expected.items():
        path = tmp_path / f"{quantity}_{name}.npz"
        assert cache_matches(path, times)
        with np.load(path) as data:
            assert data["component"].shape == (4 * num_cells, NUM_STRESS_STEPS)
            np.testing.assert_allclose(data["component"], value * stress_shape(times) * np.ones((4 * num_cells, 1)),
                                       rtol=1e-12)


@pytest.mark.parametrize("main", [create_spectrum.main, create_spectrograms_chromagrams.main])
def test_tools_with_a_point_list(legacy_run, monkeypatch, main):
    """--sampling-method PointList samples the --point-ids nodes; vasp-create-spectrograms-chromagrams also sonifies
    them."""
    fluid_ids, _, _ = get_domain_ids(legacy_run / "Mesh" / "mesh.h5", 1, 2)
    points = [str(i) for i in fluid_ids[:3]]
    _run_tool(monkeypatch, main, legacy_run, "-q", "v", "--sampling-method", "PointList", "--point-ids", *points)
    case = f"{legacy_run.parent.name}_PointList_[{', '.join(points)}]"
    if main is create_spectrum.main:
        assert peak_frequency(legacy_run / "Spectrograms" / f"v_all_psd_no_filter_{case}.csv") == \
            pytest.approx(FREQUENCY["v"], abs=0.1)
    else:
        assert len(list((legacy_run / "Spectrograms").glob(f"v_all_{glob.escape(case)}_*_spectrogram.csv"))) == 1
        assert (legacy_run / "Spectrograms" / f"v_all_sound_{case}.wav").exists()


def test_hi_pass_viz_of_stress_writes_each_component_back(legacy_run, monkeypatch):
    """vasp-create-hi-pass-viz -q stress --amplitude on vasp-compute-stress's output: read back with dolfin, the
    filtered stress is TENSOR (made symmetric from its 11, 12, 22, 23, 33 and 31 components, which the tool keeps)
    times the filtered signal at every node, and the maximum principal amplitude is the largest eigenvalue of the
    amplitude tensor at every node."""
    pytest.importorskip("configargparse")
    dolfin = pytest.importorskip("dolfin")
    from vasp.postprocessing.postprocessing_h5py import create_hi_pass_viz
    from vasp.postprocessing.postprocessing_h5py.postprocessing_h5py_common import get_eig

    num_steps = 120
    (t11, t12, t13), (_, t22, t23), (t31, _, t33) = TENSOR
    symmetric = np.array([[t11, t12, t31], [t12, t22, t23], [t31, t23, t33]])
    write_stress_strain(legacy_run, num_steps)
    (legacy_run / "Visualization_separate_domain").mkdir()
    (legacy_run / "Visualization_separate_domain" / "d.h5").touch()
    # The stress is on the whole mesh here, which stands in for the solid mesh vasp-separate-mesh writes
    shutil.copy(legacy_run / "Mesh" / "mesh.h5", legacy_run / "Mesh" / "mesh_solid.h5")
    monkeypatch.setattr(sys, "argv", ["vasp-create-hi-pass-viz", "--folder", str(legacy_run), "--start-time", "0",
                                      "--end-time", str(num_steps * DT), "-q", "stress", "--bands", "100", "200",
                                      "--amplitude"])
    create_hi_pass_viz.main()

    mesh = dolfin.Mesh()
    with dolfin.HDF5File(dolfin.MPI.comm_world, str(legacy_run / "Mesh" / "mesh.h5"), "r") as f:
        f.read(mesh, "mesh", False)
    folder = legacy_run / "Visualization_hi_pass"
    stress = dolfin.Function(dolfin.TensorFunctionSpace(mesh, "DG", 1))
    amplitude = dolfin.Function(stress.function_space())
    mps = dolfin.Function(dolfin.FunctionSpace(mesh, "DG", 1))
    for k in (50, 70):  # away from the ends, where the filter starts up
        with dolfin.XDMFFile(dolfin.MPI.comm_world, str(folder / "TrueStress_100_to_200.xdmf")) as xdmf:
            xdmf.read_checkpoint(stress, "TrueStress_100_to_200", k)
        values = _tensor_at_nodes(stress)
        # The 150 Hz part of stress_shape passes the band; its constant part doesn't
        scale = values[:, 0, 0] / symmetric[0, 0]
        # The tool writes single precision
        np.testing.assert_allclose(values, scale[:, None, None] * symmetric, rtol=1e-6,
                                   atol=1e-6 * np.abs(values).max())
        assert np.abs(scale).max() > 0.1

        with dolfin.XDMFFile(dolfin.MPI.comm_world, str(folder / "TrueStress_100_to_200_amplitude.xdmf")) as xdmf:
            xdmf.read_checkpoint(amplitude, "TrueStress_100_to_200_amplitude", k)
        with dolfin.XDMFFile(dolfin.MPI.comm_world,
                             str(folder / "TrueStress_100_to_200_max_principal_amplitude.xdmf")) as xdmf:
            xdmf.read_checkpoint(mps, "TrueStress_100_to_200_max_principal_amplitude", k)
        amplitudes = _tensor_at_nodes(amplitude)
        np.testing.assert_allclose(amplitudes, np.transpose(amplitudes, (0, 2, 1)))
        assert np.abs(amplitudes).max() > 0.1
        expected = np.array([get_eig(t) for t in amplitudes])
        np.testing.assert_allclose(_scalar_at_nodes(mps), expected, rtol=1e-6)


def _tensor_at_nodes(u) -> np.ndarray:
    """The values of a DG1 tensor function at each cell node, shape (cell nodes, 3, 3)."""
    dofmap, values = u.function_space().dofmap(), u.vector().get_local()
    mesh = u.function_space().mesh()
    cells = np.array([dofmap.cell_dofs(c) for c in range(mesh.num_cells())])  # component by component
    return values[cells].reshape(len(cells), 9, -1).transpose(0, 2, 1).reshape(-1, 3, 3)


def _scalar_at_nodes(u) -> np.ndarray:
    """The values of a DG1 scalar function at each cell node, in the order of _tensor_at_nodes."""
    dofmap, values = u.function_space().dofmap(), u.vector().get_local()
    mesh = u.function_space().mesh()
    return values[np.array([dofmap.cell_dofs(c) for c in range(mesh.num_cells())])].ravel()
