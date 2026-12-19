# SPDX-License-Identifier: GPL-3.0-or-later
"""The audio behind each pixel, as extra input planes for TextNet.

A decoded pixel is one number: the median tone over a slice of its pixel
window. The audio holds more. ``audio_planes`` reads it again for every
pixel of an image, at the times the decoder read it (``restore.read_scans``),
and lays it out on the picture's grid, one set of planes per scan:

- ``hi``: the tone in byte units over each quarter of the pixel window,
  four columns per pixel, so the recognizer sees detail along the line
  finer than the picture keeps;
- ``spread``: how far the tone wanders within the pixel window, low for a
  clean tone and high for noise;
- ``level``: the audio level over the pixel window against the image's
  median, which shows fades and bursts.

Scans are laid out as R, G, B for the RGB modes, and as Y, Cr, Cb for PD
and Robot 36 (chroma rows repeated as the decoders do). Every plane is
scaled to about ±0.5, like the picture planes (``textnet._planes``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from open_sstv.core.demod import SSTV_BLACK_HZ, SSTV_WHITE_HZ

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from open_sstv.core.modes import ModeSpec
    from open_sstv.core.restore import ScanReads

SUB = 4  # ``hi`` columns per pixel
CLAMP = 64.0  # byte units kept outside black-white (as ``restore._CLAMP``)
SPREAD_SCALE = 8.0  # byte units; ``spread`` is log1p(std / SPREAD_SCALE) / 3 - 0.5
N_PLANES = 9  # 3 ``hi`` planes (at SUB × width), then 6 at the picture's width


@dataclass(frozen=True, slots=True)
class AudioPlanes:
    """``hi`` ``(3, rows, width × SUB)``; ``lo`` ``(6, rows, width)``: 3 spread, then 3 level."""

    hi: NDArray[np.float32]
    lo: NDArray[np.float32]
    ycc: bool

    def shifted(self, rows: int, dy: int) -> AudioPlanes:
        """These planes moved down ``dy`` rows into ``rows`` rows (zeros where nothing was read)."""
        def move(a: NDArray) -> NDArray:
            out = np.zeros((a.shape[0], rows, a.shape[2]), np.float32)
            r0, r1 = max(0, -dy), min(a.shape[1], rows - dy)
            if r1 > r0:
                out[:, r0 + dy:r1 + dy] = a[:, r0:r1]
            return out
        return AudioPlanes(move(self.hi), move(self.lo), self.ycc)

    def cut(self, y0: int, y1: int, x0: int, x1: int) -> AudioPlanes:
        """Rows ``y0:y1`` and picture columns ``x0:x1``."""
        hi = self.hi[:, y0:y1, x0 * SUB:x1 * SUB].copy()
        return AudioPlanes(hi, self.lo[:, y0:y1, x0:x1].copy(), self.ycc)

    def to_bytes(self) -> dict[str, NDArray[np.uint8]]:
        """Quantised for storage (``from_bytes`` undoes it, to 1/127.5)."""
        def q(a: NDArray) -> NDArray:
            return np.clip(np.round((a + 1.0) * 127.5), 0, 255).astype(np.uint8)
        return {"hi": q(self.hi), "lo": q(self.lo), "ycc": np.array(self.ycc)}

    @staticmethod
    def from_bytes(z) -> AudioPlanes:
        def dq(a: NDArray) -> NDArray:
            return (a.astype(np.float32) / 127.5 - 1.0).astype(np.float32)
        return AudioPlanes(dq(z["hi"]), dq(z["lo"]), bool(z["ycc"]))


def _window_means(cum: NDArray, pos: NDArray) -> NDArray:
    """Mean of a track between successive positions on the last axis (``cum``: its running sum)."""
    idx = np.arange(cum.size, dtype=np.float64)
    c = np.interp(pos, idx, cum)
    return np.diff(c, axis=-1) / np.maximum(np.diff(pos, axis=-1), 1e-9)


def _scan(inst_c: NDArray, inst2_c: NDArray, env_c: NDArray, fs: int, starts: NDArray,
          offset_ms: float, span_ms: float, width: int) -> tuple[NDArray, NDArray, NDArray]:
    """One scan's ``hi`` ``(lines, width × SUB)``, spread and level ``(lines, width)``, raw."""
    span = span_ms / 1000.0 * fs
    base = starts[:, None] + offset_ms / 1000.0 * fs
    sub = base + np.arange(width * SUB + 1) * (span / (width * SUB))
    pix = base + np.arange(width + 1) * (span / width)
    hi = _window_means(inst_c, sub)
    mean = _window_means(inst_c, pix)
    var = np.maximum(_window_means(inst2_c, pix) - mean * mean, 0.0)
    level = _window_means(env_c, pix)
    return hi, np.sqrt(var), level


def audio_planes(audio: NDArray, fs: int, spec: ModeSpec, reads: ScanReads) -> AudioPlanes:
    """The audio planes of the image ``reads`` was read for (``restore.read_scans``)."""
    from open_sstv.ml.linenet import envelope

    scale = 255.0 / (SSTV_WHITE_HZ - SSTV_BLACK_HZ)
    f = np.clip((reads.inst - SSTV_BLACK_HZ) * scale, -CLAMP, 255.0 + CLAMP)
    zero = np.zeros(1)
    cum = np.concatenate([zero, np.cumsum(f)])
    cum2 = np.concatenate([zero, np.cumsum(f * f)])
    cume = np.concatenate([zero, np.cumsum(envelope(audio, fs))])
    per = [_scan(cum, cum2, cume, fs, reads.starts, o, span, spec.width) for o, span in reads.scans]
    his, spreads, levels = (list(x) for x in zip(*per, strict=True))
    if reads.family == "pd":  # Y0, Cr, Cb, Y1 per line: two rows each
        def rows2(a: NDArray) -> NDArray:
            return np.repeat(a, 2, axis=0)

        def y(k: int) -> NDArray:
            return np.stack([k[0], k[3]], axis=1).reshape(-1, k[0].shape[1])
        his = [y(his), rows2(his[1]), rows2(his[2])]
        spreads = [y(spreads), rows2(spreads[1]), rows2(spreads[2])]
        levels = [y(levels), rows2(levels[1]), rows2(levels[2])]
    elif reads.family == "robot":  # Y every line; Cr on even lines, Cb on odd
        rows = his[0].shape[0]

        def split(a: list[NDArray]) -> list[NDArray]:
            c = a[1]
            cr = np.repeat(c[0::2], 2, axis=0)[:rows]
            return [a[0], cr, _pad_rows(np.repeat(c[1::2], 2, axis=0), rows)]
        his, spreads, levels = split(his), split(spreads), split(levels)
    hi = np.stack(his) / 255.0 - 0.5
    spread = np.log1p(np.stack(spreads) / SPREAD_SCALE) / 3.0 - 0.5
    lv = np.stack(levels)
    ref = float(np.median(lv)) or 1.0
    level = np.clip(np.log(np.maximum(lv, 1e-12) / ref), -2.0, 2.0) / 4.0
    lo = np.concatenate([spread, level])
    return AudioPlanes(hi.astype(np.float32), lo.astype(np.float32), reads.family != "rgb")


def _pad_rows(a: NDArray, rows: int) -> NDArray:
    if a.shape[0] >= rows:
        return a[:rows]
    fill = a[-1:] if a.shape[0] else np.zeros((1, a.shape[1]))
    return np.concatenate([a, np.repeat(fill, rows - a.shape[0], axis=0)])


__all__ = ["SUB", "AudioPlanes", "audio_planes"]
