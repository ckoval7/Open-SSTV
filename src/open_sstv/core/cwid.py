# SPDX-License-Identifier: GPL-3.0-or-later
"""CW ID: read a Morse station ID sent after a picture.

Many stations key their callsign in Morse after the image (Open-SSTV does,
from ``core.cw``; so do QSSTV and MMSSTV). ``decode_cwid`` looks for one
in the audio that follows a picture:

1. **Tone.** A short-time spectrum, divided at each instant by its median
   across frequency so that crashes and other broadband noise cancel. The
   ID is the frequency whose level swings most between key-down and
   key-up.
2. **Extent and speed.** The tone's envelope, thresholded into marks and
   spaces, gives where the keying starts and ends and a first Morse unit
   (the one that best explains the run lengths).
3. **Grid.** Software keys CW IDs with exact timing, so the whole ID sits
   on one grid of Morse units. The unit (within 4 %) and the grid's phase
   are the ones that put the most energy into whole cells. Each cell gets
   a log-likelihood ratio, key-down against key-up, from its coherent tone
   amplitude and the key-down level near it, re-estimated from the decoded
   marks over a few passes.
4. **Text.** Dynamic programming picks the stream of Morse characters (3
   key-up units inside a word, 7 or more between words) that best explains
   the cells.

A neighbour on CW is not an ID: the tone must start within
``max_delay_s`` of where the search starts, must not have been keyed in
the seconds before it, when the picture was still being sent, and must be
within 12 dB of the picture's level.

**Trust.** A fade that swallows a mark is read, confidently, as a space,
so no per-cell confidence flags it. What does is the channel: on a steady
path the marks of a callsign have about the same amplitude. A call is
``trusted`` when its weakest mark is at least ``STEADY`` of its median one,
no key-up cell inside it holds more than ``MAX_LEAK`` of a mark, and every
other word of the ID is a callsign or a usual ID word (``DE``,
``K``, ``73``...), since a fade inside a call splits it into a fragment
and a stray letter. Scored on every hfchannel preset (840 IDs, -5 to
20 dB, ``training/eval_station_ids.py``): 95 trusted reads, none wrong.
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
#: An ID comes from the picture's transmitter: its tone is within this much
#: of the picture's level. A weaker CW signal is a neighbour.
_MAX_BELOW_PICTURE_DB = 12.0
#: A call is trusted when its weakest mark is at least this share of its
#: median mark (above the key-up level). See the module notes.
STEADY = 0.8
#: ... and no key-up cell inside it holds more than this share of the median
#: mark: a mark faded part way still leaves that much behind.
MAX_LEAK = 0.25
#: Words an ID may hold besides callsigns.
ID_WORDS = frozenset({"DE", "K", "KN", "SK", "AR", "BK", "73", "TU", "CQ", "QRZ", "SSTV", "PSE",
                      "TNX", "ES", "R", "QSL"})


@dataclass(frozen=True, slots=True)
class CwId:
    """A decoded CW ID.

    ``text`` is everything read and ``calls`` the callsigns in it.
    ``start_s`` and ``end_s`` bound the keying, ``freq_hz`` is the tone and
    ``wpm`` the measured speed. ``steadiness`` is the weakest call's
    weakest mark over its median mark (0 to 1; 0 without a call), and
    ``trusted`` says whether the calls can be shown as the sender's (see
    the module notes).
    """

    text: str
    calls: tuple[str, ...]
    start_s: float
    end_s: float
    freq_hz: float
    wpm: float
    steadiness: float
    trusted: bool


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


# --- decoding on a fixed unit grid -------------------------------------------
#
# Software keys CW IDs (MMSSTV, QSSTV, Open-SSTV) with exact timing, so the
# whole ID sits on one grid of Morse units. Each grid cell gets a
# log-likelihood ratio (key down against key up) from its coherent tone
# amplitude, judged against the key-down level near it; a fade makes cells
# uncertain instead of turning marks into spaces. Dynamic programming then
# picks the stream of valid characters (3-unit gaps inside a word, 7 or more
# between words) that best explains the cells.

_PATTERNS: dict[str, NDArray[np.int8]] = {}
for _ch, _code in _MORSE_TABLE.items():
    _cells: list[int] = []
    for _i, _el in enumerate(_code):
        if _i:
            _cells.append(0)
        _cells += [1] * (3 if _el == "-" else 1)
    _PATTERNS[_ch] = np.array(_cells, np.int8)
_CHARS = list(_PATTERNS)
_UNIT_STEPS = np.linspace(-0.04, 0.04, 17)  # unit refinements tried, as a fraction
_PHASES = 8  # grid phases tried per unit
_LEVEL_SPAN_S = 0.6  # the key-down level is the median of marks within this
_GRID_PASSES = 3


def _cells(c: NDArray, start: float, unit: float, n: int) -> NDArray[np.float64]:
    """Mean coherent tone amplitude over the middle 80 % of ``n`` cells from ``start`` (samples)."""
    a = np.round(start + (np.arange(n) + 0.1) * unit).astype(int)
    b = np.round(start + (np.arange(n) + 0.9) * unit).astype(int)
    a = np.clip(a, 0, c.size - 1)
    b = np.clip(b, 0, c.size - 1)
    return np.abs(c[b] - c[a]) / np.maximum(b - a, 1)


def _char_scores(llr: NDArray) -> dict[str, NDArray[np.float64]]:
    """For each character, the sum of the LLRs of its key-down cells if it starts at each cell."""
    n = llr.size
    out = {}
    for ch, pat in _PATTERNS.items():
        m = pat.size
        sc = np.full(n + 1, -np.inf)
        if m <= n:
            tot = np.zeros(n - m + 1)
            for o in np.flatnonzero(pat):
                tot += llr[o : o + n - m + 1]
            sc[: n - m + 1] = tot
        out[ch] = sc
    return out


def _dp(llr: NDArray) -> tuple[float, list[tuple[int, str]]]:
    """Best character stream for the cell LLRs: (score, [(start cell, character or " ")]).

    Key-up cells cost nothing, so a stream may begin and end anywhere;
    characters follow each other after exactly 3 key-up cells, or after 7
    or more (a word gap, written as a space).
    """
    n = llr.size
    sc = _char_scores(llr)
    end = np.full(n + 1, -np.inf)  # best score with a character ending just before cell i
    end_from: list[tuple[int, str] | None] = [None] * (n + 1)
    free = np.zeros(n + 1)  # best score in key-up after a word gap (or before anything)
    free_from = np.full(n + 1, -1)  # the character end that gap follows; -1: none
    for i in range(n + 1):
        if i:
            free[i], free_from[i] = free[i - 1], free_from[i - 1]
        if i >= 7 and end[i - 7] > free[i]:
            free[i], free_from[i] = end[i - 7], i - 7
        best, kind = free[i], "w"
        if i >= 3 and end[i - 3] > best:
            best, kind = end[i - 3], "c"
        if i == n:
            break
        for ch in _CHARS:
            v = sc[ch][i]
            if v == -np.inf:
                continue
            e = i + _PATTERNS[ch].size
            if best + v > end[e]:
                end[e] = best + v
                # Remember how this character was reached: after a char gap
                # (the previous end) or a word gap (``free_from``).
                end_from[e] = (i, ch if kind == "c" else ch + "\0")
    e = int(np.argmax(end))
    score = float(end[e]) if np.isfinite(end[e]) else 0.0
    out: list[tuple[int, str]] = []
    while end_from[e] is not None:
        i, tag = end_from[e]  # type: ignore[misc]
        ch = tag.rstrip("\0")
        out.append((i, ch))
        if tag.endswith("\0"):  # after a word gap
            prev = int(free_from[i])
            if prev < 0:
                break
            out.append((prev, " "))
            e = prev
        else:
            e = i - 3
    out.reverse()
    return score, out


def _grid_decode(c: NDArray, a: int, b: int,
                 unit0: float) -> tuple[list[tuple[str, float, float]], float] | None:
    """Decode the keying between samples ``a`` and ``b`` on a unit grid.

    ``c`` is the running sum of the audio mixed down by the tone, and
    ``unit0`` the first estimate of the unit in samples. Returns the words
    read, each with its steadiness (weakest mark over the median one) and
    leak (loudest key-up cell inside it over the median mark), and the unit
    in samples, or ``None``.
    """
    span = b - a
    best: tuple[float, float, float] | None = None
    for f in _UNIT_STEPS:
        u = unit0 * (1 + f)
        n = int(span / u) + 4
        for ph in range(_PHASES):
            s0 = a - 2 * u + ph * u / _PHASES
            e = _cells(c, s0, u, n)
            # On the right grid each mark fills whole cells; off it, a mark
            # splits across two, and (a/2)^2 + (a/2)^2 is half of a^2.
            fit = float(np.sum(e**2) / n * (b - a) / (n * u))
            if best is None or fit > best[0]:
                best = (fit, u, s0)
    if best is None:
        return None
    _, u, s0 = best
    n = int(span / u) + 4
    e = _cells(c, s0, u, n)
    # Key-up level and spread from the quieter cells; key-down level local.
    noise = float(np.percentile(e, 25))
    sigma = float(np.std(e[e <= np.percentile(e, 50)])) + 1e-12
    on_cells = e >= (noise + np.percentile(e, 90)) / 2
    span_cells = max(3, int(_LEVEL_SPAN_S * _FS / u))
    out: list[tuple[int, str]] = []
    llr = np.zeros(n)
    for _ in range(_GRID_PASSES):
        idx = np.flatnonzero(on_cells)
        if idx.size == 0:
            return None
        level = np.empty(n)
        for j in range(n):
            near = idx[np.abs(idx - j) <= span_cells]
            if near.size == 0:
                near = idx[np.argsort(np.abs(idx - j))[:3]]
            level[j] = np.median(e[near])
        level = np.maximum(level, noise + sigma)
        # Gaussian amplitudes around the key-up and key-down levels.
        llr = (level - noise) * (e - (level + noise) / 2) / sigma**2
        _, out = _dp(llr)
        on_cells = np.zeros(n, bool)
        for i, ch in out:
            if ch != " ":
                on_cells[i : i + _PATTERNS[ch].size] |= _PATTERNS[ch].astype(bool)
    if not out:
        return None
    # Each word's marks, for steadiness, and its key-up cells, for leaks:
    # mean cell amplitude above key-up.
    words: list[tuple[str, float, float]] = []
    cur: list[tuple[int, str]] = []
    for item in [*out, (n, " ")]:
        if item[1] != " ":
            cur.append(item)
            continue
        if cur:
            marks: list[float] = []
            gaps: list[float] = []
            for n_ch, (i0, ch) in enumerate(cur):
                pat = _PATTERNS[ch]
                if n_ch:  # the 3 key-up cells before this character
                    gaps += list(e[i0 - 3 : i0] - noise)
                k = 0
                while k < pat.size:
                    if not pat[k]:
                        gaps.append(float(e[i0 + k] - noise))
                        k += 1
                        continue
                    r = k
                    while r < pat.size and pat[r]:
                        r += 1
                    marks.append(float(e[i0 + k : i0 + r].mean() - noise))
                    k = r
            med = float(np.median(marks))
            words.append(("".join(ch for _, ch in cur),
                          min(marks) / med if med > 0 else 0.0,
                          max(gaps, default=0.0) / med if med > 0 else 1.0))
        cur = []
    return words, u
def decode_cwid(samples: NDArray, fs: int, *, start_s: float = 0.0, end_s: float | None = None,
                max_delay_s: float = 2.5) -> CwId | None:
    """Read a CW ID that starts within ``max_delay_s`` of ``start_s``.

    ``samples`` is mono audio at ``fs`` Hz; ``start_s`` is where the
    picture ended and ``end_s`` bounds the search (default: the end of
    ``samples``). Returns ``None`` when there is no keyed tone, or when it
    was already keyed before ``start_s`` or is much weaker than the picture
    (a neighbour).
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

    # Where the keying starts and ends, and a first unit, from the envelope
    # thresholded into runs; then the grid decode.
    z1 = y * np.exp(-2j * np.pi * freq * np.arange(y.size) / _FS)
    c = np.concatenate([[0], np.cumsum(z1)])
    got = _key(c, lo, start_s, max_delay_s, 64)
    if got is None:
        return None
    runs, a_t, b_t = got
    u, _ = _fit_unit(_clean(runs, 0.4 * _fit_unit(runs)[0]))
    grid = _grid_decode(c, int((a_t - lo) * _FS), int((b_t - lo) * _FS), u * _FS / 1000)
    if grid is None:
        return None
    words, unit = grid
    text = " ".join(w for w, *_ in words)
    if not text:
        return None
    is_call = [callsign.is_callsign(w) for w, *_ in words]
    calls = tuple(callsign.normalize(w) for (w, *_), ok in zip(words, is_call, strict=True) if ok)
    steady = min((st for (_, st, _), ok in zip(words, is_call, strict=True) if ok), default=0.0)
    leak = max((lk for (*_, lk), ok in zip(words, is_call, strict=True) if ok), default=1.0)
    clean = all(ok or w in ID_WORDS for (w, *_), ok in zip(words, is_call, strict=True))
    trusted = bool(calls and clean and steady >= STEADY and leak <= MAX_LEAK)
    return CwId(text, calls, a_t, b_t, freq, float(1200.0 / (unit * 1000 / _FS)), float(steady),
                trusted)


__all__ = ["ID_WORDS", "MAX_LEAK", "STEADY", "CwId", "decode_cwid"]
