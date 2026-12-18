# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Tests of the time filters of the hi-pass tool. numpy and scipy only, so they run in both environments."""
import numpy as np
import pytest
from scipy import signal

from vasp.postprocessing.temporal_filter import (Band, design_filter, filter_series, moving_rms, padding_length,
                                                 parse_bands, sampling_frequency)

FS = 1000.0
T = np.arange(1000) / FS
SLOW, FAST = np.sin(2 * np.pi * 5 * T), 0.1 * np.sin(2 * np.pi * 150 * T)
MIDDLE = slice(250, 750)  # away from the edge transients


def two_tones(columns: int = 3) -> np.ndarray:
    """(steps, columns): the slow and fast tone, scaled by 1, 2, 3, ... in the columns."""
    return np.outer(SLOW + FAST, np.arange(1, columns + 1))


@pytest.mark.parametrize("band, kept", [(Band(25, np.inf), FAST), (Band(0, 25), SLOW), (Band(100, 200), FAST),
                                        (Band(100, 200, "stop"), SLOW)])
def test_band_keeps_one_tone(band, kept):
    filtered = filter_series(two_tones(), design_filter([band], FS))
    np.testing.assert_allclose(filtered[MIDDLE], np.outer(kept, [1, 2, 3])[MIDDLE], atol=2e-3)


def test_open_top_at_nyquist_is_high_pass():
    """A pass band up to or above Nyquist is a high-pass filter, as the legacy tool clamped the top."""
    np.testing.assert_array_equal(design_filter([Band(25, FS / 2)], FS), design_filter([Band(25, np.inf)], FS))
    np.testing.assert_array_equal(design_filter([Band(25, np.inf)], FS),
                                  signal.butter(5, 25, btype="highpass", fs=FS, output="sos"))


def test_chained_bands_stop_both():
    """Several bands chain into one filter: a high-pass that also stops 140-160 Hz keeps neither tone."""
    sos = design_filter([Band(25, np.inf), Band(140, 160, "stop")], FS)
    assert np.abs(filter_series(two_tones(1), sos)[MIDDLE]).max() < 2e-3


def test_sos_matches_ba_where_ba_is_accurate():
    """Where the transfer-function form is well conditioned, SOS gives what the legacy filtfilt(b, a) gave."""
    b, a = signal.butter(5, [25, 200], btype="bandpass", fs=FS)
    x = two_tones(1)[:, 0]
    np.testing.assert_allclose(filter_series(x[:, None], design_filter([Band(25, 200)], FS))[:, 0],
                               signal.filtfilt(b, a, x), atol=1e-10)


def test_blocks_give_the_same_result(monkeypatch):
    import vasp.postprocessing.temporal_filter as tf

    x = np.random.default_rng(0).standard_normal((300, 4, 3))
    sos = design_filter([Band(25, 200)], FS)
    whole = filter_series(x, sos)
    monkeypatch.setattr(tf, "_BLOCK_VALUES", 300 * 5)
    np.testing.assert_array_equal(filter_series(x, sos), whole)
    np.testing.assert_array_equal(moving_rms(x, 20), (monkeypatch.undo(), moving_rms(x, 20))[1])
    out = x.copy()
    filter_series(out, sos, out=out)
    np.testing.assert_array_equal(out, whole)


def test_too_few_steps():
    sos = design_filter([Band(25, 200)], FS)
    with pytest.raises(ValueError, match="too few"):
        filter_series(np.zeros((padding_length(sos), 2)), sos)


def test_moving_rms_of_a_sine():
    """Over whole periods, the RMS of a sine is its amplitude / sqrt(2)."""
    rms = moving_rms(np.outer(FAST, [1, -2]), 20)  # 20 steps: three periods of 150 Hz
    np.testing.assert_allclose(rms[10:-10], np.full((len(T) - 20, 2), [0.1, 0.2]) / np.sqrt(2), rtol=1e-9)


def test_moving_rms_matches_legacy_inside():
    """Where the window is whole, the window of the legacy calculate_windowed_rms; at the ends it is cut short."""
    x = np.random.default_rng(1).standard_normal(100)
    window = 10
    valid = np.sqrt(np.convolve(x ** 2, np.ones(window) / window, mode="valid"))
    pad = (window - 1) // 2
    rms = moving_rms(x, window)
    np.testing.assert_allclose(rms[pad:pad + len(valid)], valid, rtol=1e-12)
    assert rms[0] == pytest.approx(np.sqrt(np.mean(x[:window - pad] ** 2)))
    assert rms[-1] == pytest.approx(np.sqrt(np.mean(x[-(window - pad - 1):] ** 2)))
    np.testing.assert_allclose(moving_rms(x, 1000), np.sqrt(np.mean(x ** 2)), rtol=1e-12)


def test_parse_bands_and_errors():
    assert parse_bands([25, 1000, 100, 150], ["pass", "stop"]) == [Band(25, 1000), Band(100, 150, "stop")]
    assert [b.name for b in parse_bands([25, np.inf, 0, 50])] == ["25_to_inf", "0_to_50"]
    for bounds, kinds, match in [([25], None, "pairs"), ([25, 10], None, "low < high"),
                                 ([25, 100], ["pass", "stop"], "band types"), ([25, 100], ["notch"], "'pass' or")]:
        with pytest.raises(ValueError, match=match):
            parse_bands(bounds, kinds)
    for band, match in [(Band(600, 700), "Nyquist"), (Band(0, np.inf), "every frequency"),
                        (Band(0, 100, "stop"), "inside")]:
        with pytest.raises(ValueError, match=match):
            design_filter([band], FS)


def test_sampling_frequency():
    assert sampling_frequency(T) == pytest.approx(FS)
    with pytest.raises(ValueError, match="equally spaced"):
        sampling_frequency(np.delete(T, 3))
