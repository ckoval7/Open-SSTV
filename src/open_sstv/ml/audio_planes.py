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

    def half(self) -> AudioPlanes:
        """At half scale (2 × 2 means), as ``textnet.detect_boxes`` halves the picture."""
        hh, hw = self.lo.shape[1] // 2, self.lo.shape[2] // 2
        hi = self.hi[:, :hh * 2, :hw * 2 * SUB].reshape(3, hh, 2, hw * SUB, 2).mean(axis=(2, 4))
        lo = self.lo[:, :hh * 2, :hw * 2].reshape(6, hh, 2, hw, 2).mean(axis=(2, 4))
        return AudioPlanes(hi.astype(np.float32), lo.astype(np.float32), self.ycc)

    def dense(self, rows: int, cols: int) -> NDArray[np.float32]:
        """``(3 × SUB + 6, rows, cols)``: each ``hi`` sub-column as a plane of
        its own, then ``lo``; cut or zero-padded to ``rows`` × ``cols``."""
        r, c = min(rows, self.lo.shape[1]), min(cols, self.lo.shape[2])
        out = np.zeros((3 * SUB + 6, rows, cols), np.float32)
        hi = self.hi[:, :r, :c * SUB].reshape(3, r, c, SUB).transpose(0, 3, 1, 2)
        out[:3 * SUB, :r, :c] = hi.reshape(3 * SUB, r, c)
        out[3 * SUB:, :r, :c] = self.lo[:, :r, :c]
        return out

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


MATCH = 0.5  # least luma correlation for two decodes to count as the same picture


def best_shift(a: NDArray, b: NDArray, *, max_dy: int = 16,
               max_dx: int = 4) -> tuple[int, int] | None:
    """The ``(dy, dx)`` that best lays picture ``a`` on picture ``b`` (both luma).

    ``b[y + dy, x + dx]`` matches ``a[y, x]``. ``None`` when the widths
    differ or no shift correlates by ``MATCH``: then they are not two
    decodes of one picture.
    """
    if a.shape[1] != b.shape[1]:
        return None
    a, b = a.astype(np.float64), b.astype(np.float64)
    rows, width = b.shape
    best, best_r = None, MATCH
    for dy in range(-max_dy, max_dy + 1):
        r0, r1 = max(0, dy), min(rows, a.shape[0] + dy)
        if r1 - r0 < min(rows, a.shape[0]) // 3:
            continue
        for dx in range(-max_dx, max_dx + 1):
            c0, c1 = max(0, dx), min(width, width + dx)
            u = a[r0 - dy:r1 - dy, c0 - dx:c1 - dx].ravel()
            v = b[r0:r1, c0:c1].ravel()
            if u.std() < 1e-6 or v.std() < 1e-6:
                continue
            r = float(np.corrcoef(u, v)[0, 1])
            if r > best_r:
                best, best_r = (dy, dx), r
    return best


@dataclass(frozen=True, slots=True)
class RestoredCopy:
    """A picture decoded again from its recording, as **Decode Audio** does.

    ``rgb`` is the restored picture and ``audio`` its planes; the original
    picture shows ``rgb[y, x]`` at ``(y + dy, x + dx)``.
    """

    rgb: NDArray[np.uint8]
    audio: AudioPlanes
    dy: int
    dx: int


def restored_copy(audio: NDArray, fs: int, mode: object, image: object) -> RestoredCopy | None:
    """Restore the picture in ``audio`` and lay it on ``image`` (live receive's picture).

    VIS, the refined line grid and ``restore_image`` with the LineNet steer:
    the picture **Decode Audio** reads, which TextNet reads better than the
    live one. ``None`` when the recording has no VIS or the restored
    picture doesn't match ``image``.
    """
    from open_sstv.core.decoder import _line_grid  # noqa: PLC0415
    from open_sstv.core.dsp_utils import sstv_bandpass  # noqa: PLC0415
    from open_sstv.core.modes import MODE_TABLE  # noqa: PLC0415
    from open_sstv.core.restore import restore_image  # noqa: PLC0415
    from open_sstv.core.vis import detect_vis_afc  # noqa: PLC0415

    spec = MODE_TABLE.get(mode)  # type: ignore[call-overload]
    x = np.asarray(audio, dtype=np.float64).ravel()
    if spec is None or x.size < fs:
        return None
    f = sstv_bandpass(x, fs)
    vis = detect_vis_afc(f, fs) or detect_vis_afc(f, fs, weak_signal=True)
    if vis is None:
        return None
    starts = _line_grid(spec, f, fs, vis.end, vis.offset_hz, refine=True)
    reads: list = []
    rgb = restore_image(x, fs, spec, list(starts), vis.offset_hz, vis.snr_db,
                        steer=True, reads=reads, sharp=False)
    if rgb is None or not reads:
        return None
    live = np.asarray(image.convert("L"), dtype=np.float64)  # type: ignore[attr-defined]
    luma = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    shift = best_shift(luma, live)
    if shift is None:
        return None
    return RestoredCopy(rgb, audio_planes(x, fs, spec, reads[0]), *shift)

__all__ = ["SUB", "AudioPlanes", "RestoredCopy", "audio_planes", "best_shift", "restored_copy"]
