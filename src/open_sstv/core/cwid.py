# SPDX-License-Identifier: GPL-3.0-or-later
"""CW ID: read a Morse station ID sent after a picture.

Many stations key their callsign in Morse after the image (Open-SSTV does,
from ``core.cw``; so do QSSTV and MMSSTV). ``decode_cwid`` looks for one
in the audio that follows a picture:

1. **Tone.** A short-time spectrum, divided at each instant by its median
   across frequency so that crashes and other broadband noise cancel. The
   ID is the frequency whose level swings most between key-down and
   key-up.
2. **Timing.** The tone's envelope, thresholded with hysteresis into
   marks and spaces. The Morse unit is the one that best explains every
   run length as 1 or 3 units (marks) or 1, 3 or 7 units (spaces), so the
   sending speed is measured, not assumed.
3. **Text.** Marks become dots and dashes, spaces split characters and
   words, and the table in ``core.cw`` turns them into text.

A neighbour on CW is not an ID: the tone must start within
``max_delay_s`` of where the search starts and must not have been keyed
in the seconds before it, when the picture was still being sent.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly, stft

from open_sstv.core import callsign
from open_sstv.core.cw import _MORSE_TABLE

_FS = 8000
_HOP = 32  # 4 ms spectrum frames
_NPERSEG = 256  # 31 Hz bins
_ENV_STEP = 8  # envelope at 1 ms
_FMIN, _FMAX = 300.0, 2700.0
_WPM_RANGE = (8.0, 45.0)
_MIN_CONTRAST_DB = 10.0  # key-down over key-up, in the whitened spectrum
_BEFORE_S = 2.0  # look this far before ``start_s`` for an earlier keyed tone
#: Calibrated on 600 synthetic IDs (12-35 WPM, 400-2400 Hz, -6 to 25 dB, with
#: crashes and CW neighbours) and 600 stretches with no ID: at 0.6, 93 % of
#: IDs are read right and 1 % wrong (all below -4 dB); noise, crashes and
#: picture audio read as gibberish of quality 0.14 at most.
MIN_QUALITY = 0.6
#: An ID comes from the picture's transmitter: its tone is within this much
#: of the picture's level. A weaker CW signal is a neighbour.
_MAX_BELOW_PICTURE_DB = 12.0

_FROM_MORSE = {v: k for k, v in _MORSE_TABLE.items()}


@dataclass(frozen=True, slots=True)
class CwId:
    """A decoded CW ID.

    ``text`` is everything read (``?`` for an unknown character) and
    ``calls`` the callsigns in it. ``start_s`` and ``end_s`` bound the
    keying, ``freq_hz`` is the tone and ``wpm`` the measured speed.
    ``quality`` (0 to 1) is how well the run lengths fit whole Morse
    units and how much of the text is known characters.
    """

    text: str
    calls: tuple[str, ...]
    start_s: float
    end_s: float
    freq_hz: float
    wpm: float
    quality: float


def _resample(x: NDArray, fs: int) -> NDArray[np.float64]:
    x = np.asarray(x, dtype=np.float64)
    if fs == _FS:
        return x
    g = gcd(int(fs), _FS)
    return resample_poly(x, _FS // g, int(fs) // g)


def _runs(on: NDArray[np.bool_]) -> list[tuple[bool, int]]:
    """``on`` as (state, length) runs."""
    if on.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(on.astype(np.int8))) + 1
    edges = np.concatenate([[0], cuts, [on.size]])
    return [(bool(on[a]), int(b - a)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def _fit_unit(runs: list[tuple[bool, int]]) -> tuple[float, float]:
    """The Morse unit (ms) that best fits ``runs``, and the mean misfit in units."""
    marks = np.array([n for s, n in runs if s], float)
    spaces = np.array([n for s, n in runs if not s], float)
    best = (np.inf, 60.0)
    for wpm in np.arange(*_WPM_RANGE, 0.25):
        u = 1200.0 / wpm
        em = np.minimum(np.abs(marks - u), np.abs(marks - 3 * u)) / u
        es = np.minimum.reduce([np.abs(spaces - k * u) for k in (1, 3, 7)]) / u
        es = np.where(spaces > 7 * u, 0.0, es)  # long pauses end words or the ID
        cost = (em.sum() + es.sum()) / max(1, marks.size + spaces.size)
        if cost < best[0]:
            best = (cost, u)
    return best[1], best[0]


def _clean(runs: list[tuple[bool, int]], short: float) -> list[tuple[bool, int]]:
    """Fold runs shorter than ``short`` ms into their neighbours (noise flicker)."""
    out: list[tuple[bool, int]] = []
    for s, n in runs:
        if out and (n < short or out[-1][0] == s):
            out[-1] = (out[-1][0], out[-1][1] + n)
        else:
            out.append((s, n))
    return out


def _decode_runs(runs: list[tuple[bool, int]], u: float) -> str:
    text, sym = "", ""
    for s, n in runs:
        if s:
            sym += "." if n < 2 * u else "-"
            continue
        if n < 2 * u:
            continue
        if sym:
            text += _FROM_MORSE.get(sym, "?")
            sym = ""
        if n >= 5 * u:
            text += " "
    if sym:
        text += _FROM_MORSE.get(sym, "?")
    return " ".join(text.split())


def _key(c: NDArray, lo: float, start_s: float, max_delay_s: float,
         w: int) -> tuple[list[tuple[bool, int]], float, float] | None:
    """Key-down runs (1 ms steps) from the tone's running sum ``c``, smoothed over ``w`` samples.

    Returns the runs from the first mark after ``start_s`` to the last one
    before 3 s of silence, with their start and end times, or ``None``.
    """
    env = np.abs(c[w:] - c[:-w])[::_ENV_STEP]
    env_t = lo + (np.arange(env.size) * _ENV_STEP + w / 2) / _FS
    sel = env_t >= start_s
    if sel.sum() < 100:
        return None
    on_lvl, off_lvl = np.percentile(env[sel], 92), np.percentile(env[sel], 25)
    if 20 * np.log10(on_lvl / max(off_lvl, 1e-12)) < _MIN_CONTRAST_DB:
        return None
    # Half way in amplitude: a boxcar's edge is a linear ramp, so crossing
    # its middle neither lengthens nor shortens marks, whatever the SNR.
    mid, hyst = (on_lvl + off_lvl) / 2, 0.1 * (on_lvl - off_lvl)
    on = np.zeros(env.size, bool)
    state = False
    for i, v in enumerate(env):
        state = v > mid - hyst if state else v > mid + hyst
        on[i] = state
    idx = np.flatnonzero(on & sel)
    if idx.size == 0 or env_t[idx[0]] > start_s + max_delay_s:
        return None
    a = idx[0]
    gaps = np.flatnonzero(np.diff(idx) > 3000)  # 3 s of silence ends the ID
    b = idx[gaps[0]] if gaps.size else idx[-1]
    return _runs(on[a : b + 1]), float(env_t[a]), float(env_t[b])


def decode_cwid(samples: NDArray, fs: int, *, start_s: float = 0.0, end_s: float | None = None,
                max_delay_s: float = 2.5, min_quality: float = MIN_QUALITY) -> CwId | None:
    """Read a CW ID that starts within ``max_delay_s`` of ``start_s``.

    ``samples`` is mono audio at ``fs`` Hz; ``start_s`` is where the
    picture ended and ``end_s`` bounds the search (default: the end of
    ``samples``). Returns ``None`` when there is no keyed tone, when it was
    already keyed before ``start_s``, or when the reading's quality is
    under ``min_quality``.
    """
    x = np.asarray(samples)
    if x.ndim != 1 or fs < 1000:
        return None
    lo = max(0.0, start_s - _BEFORE_S)
    hi = x.size / fs if end_s is None else min(end_s, x.size / fs)
    if hi - start_s < 0.5:
        return None
    y = _resample(x[int(lo * fs) : int(hi * fs)], fs)
    y = y - y.mean()
    f, t, z = stft(y, _FS, nperseg=_NPERSEG, noverlap=_NPERSEG - _HOP, boundary=None)
    band = (f >= _FMIN) & (f <= _FMAX)
    p = np.abs(z[band]) ** 2 + 1e-20
    fb = f[band]
    # Whiten: each frame against its own median across frequency.
    lp = 10 * np.log10(p / np.median(p, axis=0, keepdims=True))
    t_abs = lo + t
    after = (t_abs >= start_s) & (t_abs <= start_s + max_delay_s + 30.0)
    if after.sum() < 20:
        return None
    hi_lvl = np.percentile(lp[:, after], 90, axis=1)
    lo_lvl = np.percentile(lp[:, after], 30, axis=1)
    k = int(np.argmax(hi_lvl - lo_lvl))
    if hi_lvl[k] - lo_lvl[k] < _MIN_CONTRAST_DB:
        return None
    # Refine the tone to a fraction of a bin over the loud frames.
    loud = after & (lp[k] > (hi_lvl[k] + lo_lvl[k]) / 2)
    spec = p[:, loud].mean(axis=1)
    if 0 < k < spec.size - 1:
        a, b, c = np.log(spec[k - 1 : k + 2])
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) < 0 else 0.0
    else:
        d = 0.0
    freq = float(fb[k] + d * (fb[1] - fb[0]))

    # Keyed before the search window? Count only frames where the tone
    # stands as a narrow line above the bins around it: picture audio
    # spreads over 1500-2300 Hz, a carrier or CW is narrow.
    nb = np.r_[k - 6 : k - 2, k + 3 : k + 7]
    nb = nb[(nb >= 0) & (nb < lp.shape[0])]
    line = lp[k] - lp[nb].mean(axis=0)
    early = t_abs < start_s - 0.25
    if early.sum() >= 50 and (line[early] > 8.0).mean() > 0.15:
        return None  # keyed while the picture was still on the air
    if early.sum() >= 50:
        pic = (fb >= 1100) & (fb <= 2400)
        pic_pow = p[pic][:, early].sum(axis=0).mean()
        cw_pow = p[max(0, k - 1) : k + 2][:, loud].sum(axis=0).mean()
        if 10 * np.log10(cw_pow / pic_pow) < -_MAX_BELOW_PICTURE_DB:
            return None  # much weaker than the picture: someone else

    # Envelope at the tone, 1 ms steps: first smoothed over 8 ms to measure
    # the speed, then over half a unit, which is close to a matched filter.
    z1 = y * np.exp(-2j * np.pi * freq * np.arange(y.size) / _FS)
    c = np.concatenate([[0], np.cumsum(z1)])
    got = _key(c, lo, start_s, max_delay_s, 64)
    if got is None:
        return None
    runs, a_t, b_t = got
    u, _ = _fit_unit(runs)
    got = _key(c, lo, start_s, max_delay_s, int(np.clip(u * _FS / 2000, 64, 480)))
    if got is None:
        return None
    runs, a_t, b_t = got
    u, _ = _fit_unit(runs)
    runs = _clean(runs, 0.4 * u)
    u, misfit = _fit_unit(runs)
    text = _decode_runs(runs, u)
    if not text:
        return None
    known = sum(ch != "?" for ch in text.replace(" ", "")) / max(1, len(text.replace(" ", "")))
    quality = float(max(0.0, 1.0 - 2.0 * misfit) * known)
    if quality < min_quality:
        return None
    calls = tuple(tk.text for tk in callsign.tokens(text) if tk.kind == "call")
    return CwId(text, calls, a_t, b_t, freq, 1200.0 / u, quality)


__all__ = ["MIN_QUALITY", "CwId", "decode_cwid"]
