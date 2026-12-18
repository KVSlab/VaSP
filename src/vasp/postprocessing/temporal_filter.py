# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Ottar Hellan, Simula Research Laboratory
"""Filtering of time series in time, with numpy and scipy only: Butterworth band filters applied forward and
backward (zero phase), and a moving root-mean-square amplitude.

The filters are designed as second-order sections (``output="sos"``), which stay accurate where the
transfer-function form (b, a) of the legacy tools loses precision: an order-5 band-pass with a 25 Hz low cut is
unstable in (b, a) form at a sampling frequency of 20 kHz.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing as npt
from scipy import signal

# Columns filtered at once, to bound the temporary arrays of sosfiltfilt
_BLOCK_VALUES = 2 ** 24


@dataclass(frozen=True)
class Band:
    """A frequency band in Hz that a filter passes or stops. ``low = 0`` and ``high = inf`` leave that side open:
    a pass band with an open side is a high-pass or low-pass filter."""

    low: float
    high: float
    kind: str = "pass"

    def __post_init__(self) -> None:
        if self.kind not in {"pass", "stop"}:
            raise ValueError(f"A band is 'pass' or 'stop', not '{self.kind}'")
        if not 0 <= self.low < self.high:
            raise ValueError(f"Band {self.low} to {self.high} Hz: need 0 <= low < high")

    @property
    def name(self) -> str:
        bounds = f"{self.low:g}_to_{self.high:g}"
        return bounds if self.kind == "pass" else f"stop_{bounds}"


def parse_bands(bounds: Sequence[float], kinds: Sequence[str] | None = None) -> list[Band]:
    """Bands from pairs of bounds, ``[low1, high1, low2, high2, ...]``, and one kind for each (default pass)."""
    if len(bounds) == 0 or len(bounds) % 2:
        raise ValueError(f"Give the bands as pairs of low and high frequencies, not {list(bounds)}")
    num = len(bounds) // 2
    kinds = list(kinds) if kinds else ["pass"] * num
    if len(kinds) != num:
        raise ValueError(f"{num} bands but {len(kinds)} band types")
    return [Band(float(bounds[2 * i]), float(bounds[2 * i + 1]), kinds[i]) for i in range(num)]


def design_filter(bands: Sequence[Band], fs: float, order: int = 5) -> npt.NDArray[np.float64]:
    """Second-order sections of a Butterworth filter of ``order`` for each band, chained: a signal passes the
    chain if it passes every band's filter. Band edges at or above the Nyquist frequency ``fs / 2`` are open."""
    nyquist = fs / 2
    sections = []
    for band in bands:
        if band.low >= nyquist:
            raise ValueError(f"Band {band.name} Hz starts above the Nyquist frequency {nyquist:g} Hz")
        has_low, has_high = band.low > 0, band.high < nyquist
        if band.kind == "stop":
            if not (has_low and has_high):
                raise ValueError(f"Stop band {band.name} Hz must lie inside 0 to {nyquist:g} Hz")
            sos = signal.butter(order, [band.low, band.high], btype="bandstop", fs=fs, output="sos")
        elif has_low and has_high:
            sos = signal.butter(order, [band.low, band.high], btype="bandpass", fs=fs, output="sos")
        elif has_low:
            sos = signal.butter(order, band.low, btype="highpass", fs=fs, output="sos")
        elif has_high:
            sos = signal.butter(order, band.high, btype="lowpass", fs=fs, output="sos")
        else:
            raise ValueError(f"Band {band.name} Hz passes every frequency up to Nyquist ({nyquist:g} Hz)")
        sections.append(sos)
    return np.vstack(sections)


def padding_length(sos: npt.NDArray[np.float64]) -> int:
    """The edge padding of :py:func:`scipy.signal.sosfiltfilt`; a series must be longer than this."""
    zeros = min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return 3 * (2 * len(sos) + 1 - zeros)


def filter_series(values: npt.NDArray[np.floating], sos: npt.NDArray[np.float64],
                  out: npt.NDArray[np.floating] | None = None) -> npt.NDArray[np.floating]:
    """Filter each column of ``values`` (steps, columns) forward and backward in time with ``sos``, a few
    columns at a time. ``out`` may be ``values`` itself."""
    num_steps = values.shape[0]
    if num_steps <= padding_length(sos):
        raise ValueError(f"{num_steps} steps are too few for this filter: it needs more than "
                         f"{padding_length(sos)}. Use a longer window or a lower filter order")
    out = np.empty_like(values) if out is None else out
    flat_in, flat_out = values.reshape(num_steps, -1), out.reshape(num_steps, -1)
    block = max(1, _BLOCK_VALUES // num_steps)
    for c in range(0, flat_in.shape[1], block):
        flat_out[:, c:c + block] = signal.sosfiltfilt(sos, flat_in[:, c:c + block], axis=0)
    return out


def moving_rms(values: npt.NDArray[np.floating], window: int) -> npt.NDArray[np.float64]:
    """Root-mean-square of each column of ``values`` (steps, ...) over a centred window of ``window`` steps.

    Where the window is whole, step i averages steps ``i - (window - 1) // 2`` to ``i + window // 2``, as the
    legacy ``calculate_windowed_rms`` did. Near the ends the window is cut short at the series' ends, where the
    legacy tool wrote zeros.
    """
    if window < 1:
        raise ValueError(f"The window must be at least one step, not {window}")
    n = values.shape[0]
    first = np.arange(n) - (window - 1) // 2
    lo, hi = np.clip(first, 0, n), np.clip(first + window, 0, n)
    count = (hi - lo).reshape((n,) + (1,) * (values.ndim - 1))
    out = np.empty(values.shape, dtype=np.float64)
    flat_in, flat_out = values.reshape(n, -1), out.reshape(n, -1)
    block = max(1, _BLOCK_VALUES // n)
    for c in range(0, flat_in.shape[1], block):
        cumulative = np.zeros((n + 1, flat_in[:, c:c + block].shape[1]))
        np.cumsum(np.square(flat_in[:, c:c + block], dtype=np.float64), axis=0, out=cumulative[1:])
        mean_square = (cumulative[hi] - cumulative[lo]) / count.reshape(n, 1)
        flat_out[:, c:c + block] = np.sqrt(np.maximum(mean_square, 0))
    return out


def sampling_frequency(times: Sequence[float] | npt.NDArray[np.floating], rtol: float = 1e-6) -> float:
    """1 / the time step of equally spaced ``times``; raises if they are not equally spaced."""
    times = np.asarray(times, dtype=np.float64)
    if len(times) < 2:
        raise ValueError(f"{len(times)} steps selected: filtering needs more")
    dt = np.diff(times)
    if not np.allclose(dt, dt.mean(), rtol=rtol, atol=0) or dt.mean() <= 0:
        raise ValueError(f"The selected steps are not equally spaced (time step {dt.min():.6g} to {dt.max():.6g}): "
                         "pick a window, or a stride, with a constant time step")
    return 1 / float(dt.mean())
