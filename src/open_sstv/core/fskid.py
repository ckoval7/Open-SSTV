# SPDX-License-Identifier: GPL-3.0-or-later
"""FSK ID: the callsign MMSSTV, QSSTV and others send after a picture.

The format, as QSSTV's receiver reads it (``src/sstv/visfskid.cpp``):

* bits of 22 ms; 1900 Hz is a 1 and 2100 Hz a 0;
* characters of 6 bits, least significant first, each one ASCII − 0x20;
* a leader (1500 Hz, then 2100 Hz, then 1900 Hz), the start symbol 0x2A,
  the callsign (up to 9 characters in QSSTV), the end symbol 0x01, and a
  checksum: the XOR of the callsign's 6-bit values.

``decode_fskid`` does not rely on the leader. It looks for the start
symbol at every bit timing and over a range of tuning offsets, and keeps
a frame only when its characters are callsign characters and the
checksum matches. Noise and picture audio pass those tests rarely, and a
frame that does must also parse as a callsign (``callsign.is_callsign``),
unless the caller asks for any text.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

from open_sstv.core import callsign

BIT_S = 0.022
ONE_HZ = 1900.0
ZERO_HZ = 2100.0
START = 0x2A
END = 0x01
MAX_CHARS = 12
MIN_CHARS = 3
#: Characters accepted in a callsign frame; anything else ends the frame.
CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-")

_FS = 8000
_BIT = round(BIT_S * _FS)  # 176 samples
_OFFSETS = np.arange(-150.0, 151.0, 25.0)  # tuning offsets searched, Hz
_MIN_SOFT = 0.15  # a header bit must favour one tone by this much
#: A frame is kept when ``margin - _LEADER_WEIGHT * leader`` reaches this.
#: On 824 recordings (corpus, card corpus, on air), picture audio that
#: passes the header, character and checksum tests scores 0.69 at most;
#: real on-air IDs score 0.77 and up, synthetic ones at -8 dB about 0.87.
MIN_SCORE = 0.72
_LEADER_WEIGHT = 0.25
_WEAK = 0.3
_LEADER = ((1500.0, 0.300), (ZERO_HZ, 0.100), (ONE_HZ, BIT_S))


@dataclass(frozen=True, slots=True)
class FskId:
    """A decoded FSK ID.

    ``text`` is the callsign as sent. ``start_s`` and ``end_s`` bound the
    frame (start symbol to checksum) in the input's time base.
    ``offset_hz`` is the tuning offset it was found at, and ``margin`` the
    mean, over the frame's bits, of how strongly each favours its tone
    (0 to 1). ``leader`` is the same measure over the four bits before the
    start symbol, where the 2100 Hz leader sits: near -1 when it is there.
    ``weak_bits`` counts the frame's bits that favour their tone by less
    than ``_WEAK``: a fade that corrupts bits leaves them weak.
    """

    text: str
    start_s: float
    end_s: float
    offset_hz: float
    margin: float
    leader: float
    weak_bits: int = 0

    @property
    def score(self) -> float:
        """Evidence that this is a real ID; ``MIN_SCORE`` or more is kept."""
        return self.margin - _LEADER_WEIGHT * self.leader


def _symbols(text: str) -> list[int]:
    vals = [ord(c) - 0x20 for c in text.upper() if c in CHARS]
    chk = 0
    for v in vals:
        chk ^= v
    return [START, *vals, END, chk]


def make_fskid(text: str, sample_rate: int, *, amplitude: float = 0.5,
               leader: bool = True) -> NDArray[np.float32]:
    """Synthesize an FSK ID for ``text`` (phase-continuous, float32)."""
    segs: list[tuple[float, float]] = list(_LEADER) if leader else []
    for v in _symbols(text):
        segs += [(ONE_HZ if (v >> j) & 1 else ZERO_HZ, BIT_S) for j in range(6)]
    # Durations accumulate in samples from the start so bits do not drift.
    edges = np.round(np.cumsum([0.0] + [d for _, d in segs]) * sample_rate).astype(int)
    freq = np.empty(edges[-1])
    for (f, _), a, b in zip(segs, edges[:-1], edges[1:], strict=True):
        freq[a:b] = f
    phase = 2 * np.pi * np.cumsum(freq) / sample_rate
    return (amplitude * np.sin(phase)).astype(np.float32)


def _resample(x: NDArray, fs: int) -> NDArray[np.float64]:
    x = np.asarray(x, dtype=np.float64)
    if fs == _FS:
        return x
    g = gcd(int(fs), _FS)
    return resample_poly(x, _FS // g, int(fs) // g)


def _tone_power(x: NDArray, f: float) -> NDArray[np.float64]:
    """Coherent power at ``f`` over every window of one bit: ``out[s]`` covers ``x[s:s+_BIT]``."""
    z = x * np.exp(-2j * np.pi * f * np.arange(x.size) / _FS)
    c = np.concatenate([[0], np.cumsum(z)])
    return np.abs(c[_BIT:] - c[:-_BIT]) ** 2


def _groups(idx: NDArray) -> list[NDArray]:
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > _BIT // 4) + 1
    return np.split(idx, cuts)


def _parse(soft: NDArray, s: int) -> tuple[str, int, float, int] | None:
    """Read a frame whose start symbol begins at ``s``: (text, end sample, margin, weak bits)."""
    used: list[float] = []

    def sym(k: int) -> int | None:
        pos = s + (6 * k + np.arange(6)) * _BIT
        if pos[-1] >= soft.size:
            return None
        bits = soft[pos]
        used.extend(np.abs(bits))
        return int(sum(1 << j for j in range(6) if bits[j] > 0))

    if sym(0) != START:
        return None
    text, chk = "", 0
    for k in range(1, MAX_CHARS + 2):
        v = sym(k)
        if v is None:
            return None
        if v == END:
            if len(text) < MIN_CHARS or sym(k + 1) != chk:
                return None
            return (text, s + 6 * (k + 2) * _BIT, float(np.mean(used)),
                    int(np.sum(np.array(used) < _WEAK)))
        c = chr(v + 0x20)
        if c not in CHARS:
            return None
        text += c
        chk ^= v
    return None


def decode_fskid(samples: NDArray, fs: int, *, start_s: float = 0.0,
                 end_s: float | None = None, require_call: bool = True,
                 min_score: float = MIN_SCORE) -> list[FskId]:
    """Find every FSK ID in ``samples[start_s:end_s]``, in time order.

    ``samples`` is mono audio at ``fs`` Hz. Frames found at several
    offsets or timings are reported once, at the best score. With
    ``require_call`` (the default) the text must parse as a callsign;
    frames scoring under ``min_score`` are dropped.
    """
    x = np.asarray(samples)
    if x.ndim != 1 or fs < 1000:
        return []
    a = max(0, int(start_s * fs))
    b = x.size if end_s is None else min(x.size, int(end_s * fs))
    if b - a < fs * 6 * 4 * BIT_S:  # shorter than the shortest frame
        return []
    y = _resample(x[a:b], fs)
    y = y - y.mean()
    hdr = np.array([(START >> j) & 1 for j in range(6)], bool)
    found: list[FskId] = []
    for off in _OFFSETS:
        p1, p0 = _tone_power(y, ONE_HZ + off), _tone_power(y, ZERO_HZ + off)
        soft = (p1 - p0) / (p1 + p0 + 1e-20)
        n = soft.size - 5 * _BIT
        if n <= 0:
            continue
        ok = np.ones(n, bool)
        for j in range(6):
            w = soft[j * _BIT : j * _BIT + n]
            ok &= ((w > 0) == hdr[j]) & (np.abs(w) > _MIN_SOFT)
        for g in _groups(np.flatnonzero(ok)):
            # The middle of a run of matching timings is the bit centre.
            s = int(g[g.size // 2])
            got = _parse(soft, s)
            if got is None:
                continue
            text, e, margin, weak = got
            if require_call and not callsign.is_callsign(text):
                continue
            lead = soft[max(0, s - 5 * _BIT) : max(0, s - _BIT)]
            hit = FskId(text, start_s + s / _FS, start_s + e / _FS, float(off), margin,
                        float(lead.mean()) if lead.size else 0.0, weak)
            if hit.score < min_score:
                continue
            same = [h for h in found if h.text == text and abs(h.start_s - hit.start_s) < 0.5]
            if not same:
                found.append(hit)
            elif same[0].score < hit.score:
                found[found.index(same[0])] = hit
    return sorted(found, key=lambda h: h.start_s)


__all__ = ["BIT_S", "CHARS", "END", "MIN_SCORE", "ONE_HZ", "START", "ZERO_HZ", "FskId",
           "decode_fskid", "make_fskid"]
