# SPDX-License-Identifier: GPL-3.0-or-later
"""Reduce noise in SSTV images decoded from recordings.

``restore_image`` produces a sharp image by default. ``sharp=False`` returns
the smoother image used for text recognition.

1. Estimate SNR from the sync pulses across the image.
2. Demodulate at the live cutoff for line timing and text recognition.
   For the sharp image, demodulate again at 1.6 times that cutoff for
   0.23 ms pixels and 1.25 times for 0.46 ms pixels. Interpolate linearly
   between these durations and limit the cutoff to 1900 Hz. In Robot 36
   and PD modes, use the wider passband only for luma.
3. Sample each pixel in floating point. At local SNRs up to 12 dB, use
   a power-weighted average over the pixel. At 20 dB and above, use the
   median over the central 60 %. Blend linearly between these limits.
4. In RGB modes, correct scan offsets of at least a quarter pixel and
   reconstruct damaged single-colour scans from nearby rows.
5. Apply non-local means more strongly to colour differences than to
   luma. Give less weight to noisy rows and weak pixels.
6. Sharpen luma edges above the noise level, replace isolated colour
   specks with the local median, and compensate for lost saturation.
   For the sharp image, add back up to half the residual after smoothing.
   Reduce the fraction for noisy rows and fades. Apply this correction
   only to luma in Robot 36 and PD modes.
7. Clip the final RGB values to the byte range.

With exact line timing, the smoother copy improved PSNR over live decoding
by 3–6 dB at 0–20 dB SNR and 2–3.4 dB at -5 dB SNR in simulations of
Martin M1, Scottie S1, PD 120, and Robot 36.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from open_sstv.core import robot36_dsp
from open_sstv.core.decoder import (
    _PIXEL_DECODERS,
    _decode_martin_rgb,
    _decode_pasokon_rgb,
    _decode_pd,
    _decode_robot36,
    _decode_scottie_rgb,
    _decode_wraase_rgb,
)
from open_sstv.core.demod import (
    SSTV_BLACK_HZ,
    SSTV_WHITE_HZ,
    _luma_pixel_ms,
    baseband_steps,
    demod_bandwidth_for_snr,
    step_frequency,
)
from open_sstv.core.dsp_utils import sstv_bandpass
from open_sstv.core.sync_detect import _measure_sync_tone

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from open_sstv.core.modes import ModeSpec

#: Lowpass cutoff in Hz by image SNR (dB in 2500 Hz), for pixels of
#: ``_LONG_PIXEL_MS`` (Martin M1) and ``_SHORT_PIXEL_MS`` (Martin M2,
#: PD 120) and interpolated between them. Each value is the best cutoff
#: from a sweep of 500-2300 Hz followed by ``_denoise``. Shorter pixels
#: need more bandwidth for the same edge sharpness.
_BW_SNR_DB: tuple[float, ...] = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0)
_BW_LONG_HZ: tuple[float, ...] = (500.0, 500.0, 700.0, 900.0, 1200.0, 1350.0, 1500.0)
_BW_SHORT_HZ: tuple[float, ...] = (500.0, 600.0, 850.0, 1200.0, 1500.0, 1800.0, 1900.0)
_LONG_PIXEL_MS = 0.46
_SHORT_PIXEL_MS = 0.23
#: Demodulate wider than the live decoder (the table above), counting on
#: strong smoothing to clear the extra noise. Off: the live decoder's
#: cutoff, which suits the light smoothing that keeps texture (+1 to 5 dB
#: PSNR over the wide cutoff at ``_LUMA_FLOOR`` 0).
_WIDE_BANDWIDTH = False

#: The picture is read with this many times ``restore_bandwidth``, by pixel
#: time (``_SHORT_PIXEL_MS``, ``_LONG_PIXEL_MS``; longer pixels need less),
#: up to ``_PICTURE_MAX_HZ``, and this share of what smoothing removes is put
#: back. At the live decoder's cutoff, thin coloured lettering (a Martin M2
#: pixel is 0.23 ms) lost two thirds of its contrast, and smoothing then
#: spread it into the gaps between strokes. A grainy sharp picture reads
#: better than a clean smeared one, though its PSNR is lower.
_PICTURE_WIDEN = (1.6, 1.25)
_PICTURE_MAX_HZ = 1900.0
_KEEP_GRAIN = 0.5

#: Share of each pixel window read by the median, centred (as ``sample_pixels``).
_PIXEL_SHARE = 0.6

#: Local SNR in dB is the image SNR plus 10 log10(pixel power / mean image power).
#: Use the power-weighted average through 12 dB and the median from 20 dB.
#: Between the thresholds, increase the median weight linearly from zero to one.
#: On steady Martin M1 and Scottie S1 signals, the median gave higher PSNR
#: above about 15 dB SNR. The difference exceeded 1 dB at 30 dB SNR.
_AVERAGE_BELOW_DB = 12.0
_MEDIAN_ABOVE_DB = 20.0

#: Bounds on the ratio of median row power to pixel power before row normalisation.
_TRUST_LIMITS = (0.25, 8.0)

#: Plane values outside black-white are kept up to this many byte units
#: so averaging stays unbiased, but FM clicks are capped.
_CLAMP = 64.0

#: Non-local means: search radius and patch radius in pixels, and the
#: filtering strength relative to the noise level for luma and colour.
#: Lighter than the PSNR optimum (0.8 and 1.5), which washed out colour
#: and smeared fine detail: on the card corpus PSNR is 0.6 dB lower, but
#: colour saturation kept rises from 86 % to 91 % (with the saturation
#: restore below).
_SEARCH = 5
_PATCH = 1
_LUMA_H = 0.65
_CHROMA_H = 0.7
#: Share of the expected patch distance (from noise alone) that counts as
#: a perfect match. At 1 every patch within the noise is averaged in at
#: full weight, whatever h is, which flattened fine texture (snow, fur,
#: grain) into a plastic look. Luma takes 0: weight falls from the first
#: difference, and h alone sets how far.
_LUMA_FLOOR = 0.0
_CHROMA_FLOOR = 1.0
#: Isolated colour spots left after smoothing: colour more than this many
#: times the row's colour noise from its 5x5 median is replaced by the
#: median (0 turns it off). An FM click in a colour scan leaves a
#: saturated spot that no similar patch averages away.
_DESPOT = 2.0
#: Luma sharpening after smoothing: a horizontal unsharp mask (amount
#: ``_UNSHARP``, Gaussian sigma ``_UNSHARP_SIGMA`` px) against the
#: demodulator's lowpass, which softens edges along each line. Applied in
#: full only at edges over twice the noise left after smoothing, ramping in
#: from ``_UNSHARP_GATE`` times it, so flat areas and fine texture keep
#: their noise as it is. Ungated, it sharpened the noise and lost on PSNR
#: and edge fidelity alike; gated, edge fidelity on synthetic signals rose
#: from 0.281 to 0.300 for 0.45 dB of PSNR.
_UNSHARP = 1.0
_UNSHARP_SIGMA = 1.0
_UNSHARP_GATE = 1.0
_UNSHARP_FULL_DB = 20.0
_UNSHARP_NONE_DB = 30.0
#: Half-height chroma (PD, Robot 36) is searched further vertically.
_HALF_CHROMA_SEARCH = 7

#: A row counts as noisier than the image only above this multiple of
#: the median row level, so image detail does not mark clean rows noisy.
_ROW_GATE = 1.5

#: What ``_vertical_ratio`` measures on a row of white noise, per unit of
#: noise level, by number of planes (measured on Gaussian noise). Its
#: median row is floored here: on a flat picture with no noise, the median
#: row disagrees with nothing, and dividing by it made every row of text
#: look hundreds of times noisier than the image (noiseless Robot 36).
_NOISE_ROW_LEVEL = {1: 0.21, 2: 0.90, 3: 1.73}

#: Scan repair (RGB modes): a colour's scan on one line is rebuilt when it
#: disagrees with its own rows above and below by ``_SCAN_GATE`` times the
#: image's usual row-to-row disagreement, and by ``_SCAN_SPECIFIC`` times
#: as much as the other two colours do on that line (a burst or a fade in
#: one of the three scans, not a whole bad line or picture content). A
#: rebuilt scan is an estimate, so its row counts as ``_SCAN_DISTRUST``
#: times noisier in the denoiser: trusted, its errors spread to the rows
#: around it and the repair lost up to 1 dB at the lighter strength.
_SCAN_REPAIR = True
_SCAN_GATE = 2.0
_SCAN_SPECIFIC = 2.0
#: ... and only when it disagrees by at least this many byte units: on a
#: noiseless picture the relative tests flag rows that differ by under 2.
_SCAN_MIN_UNITS = 6.0
_SCAN_DISTRUST = 2.0

#: Colour alignment (RGB modes): each scan's offset is estimated against
#: the others from the picture's vertical edges, to within this many
#: pixels; a shift under ``_ALIGN_MIN_PX`` is left alone, and a pair whose
#: correlation peak beats every lag two or more pixels away by less than
#: ``_ALIGN_MIN_PEAK`` is not trusted.
_ALIGN = True
_ALIGN_MAX_PX = 3
_ALIGN_MIN_PX = 0.25
_ALIGN_MIN_PEAK = 0.05
_ALIGN_ROWS = 15
_ALIGN_MIN_LINES = 64

#: Saturation restore: smoothing colour pulls it towards its neighbours,
#: which washes out small coloured detail. The denoised colour planes are
#: scaled back up, over ``_SAT_WINDOW``-pixel neighbourhoods, to the
#: colour energy the noisy planes carry less what the noise adds, and
#: never down. Per family: (noise allowed for, in multiples of the measured
#: noise energy; largest gain). RGB modes take the full restore, which also
#: raised PSNR; the half-resolution colour of Robot 36 and PD is noisier,
#: and the full restore cost up to 0.7 dB there, so it is gentler.
_SAT_RESTORE = True
_SAT_WINDOW = 5
_SAT_RGB = (1.0, 1.5)
_SAT_YCC = (1.5, 1.3)

#: Orthonormal luma / colour-difference basis for RGB modes. Noise that
#: is independent in R, G and B stays independent and equal here.
_OPPONENT = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -2.0, 1.0]])
_OPPONENT /= np.linalg.norm(_OPPONENT, axis=1, keepdims=True)

Cancel = Callable[[], bool]


def image_snr(
    audio: NDArray, fs: int, spec: ModeSpec, starts: list[int], offset_hz: float
) -> float:
    """Return the SNR in dB (2500 Hz) over the sync pulses of one image.

    ``audio`` contains mono samples at ``fs`` Hz and ``starts`` the sync
    indices of successive lines of ``spec``. Return NaN when the pulses
    cannot be measured.
    """
    s = np.asarray(starts, dtype=np.float64)
    if s.size < 2:
        return float("nan")
    period = float(np.polyfit(np.arange(s.size), s, 1)[0])
    lo = int(max(0.0, s[0] - 0.01 * fs))
    hi = int(min(audio.size, s[-1] + period))
    if hi - lo < 2:
        return float("nan")
    filt = sstv_bandpass(audio[lo:hi], fs, offset_hz)
    return _measure_sync_tone(filt, fs, spec, s[0] - lo, period, offset_hz)[1]


def restore_bandwidth(snr_db: float, spec: ModeSpec) -> float:
    """Return the demodulator lowpass in Hz for ``restore_image`` at ``snr_db``."""
    if not _WIDE_BANDWIDTH:
        return float(demod_bandwidth_for_snr(snr_db, spec))
    long_hz = float(np.interp(snr_db, _BW_SNR_DB, _BW_LONG_HZ))
    short_hz = float(np.interp(snr_db, _BW_SNR_DB, _BW_SHORT_HZ))
    t = (_luma_pixel_ms(spec) - _SHORT_PIXEL_MS) / (_LONG_PIXEL_MS - _SHORT_PIXEL_MS)
    return short_hz + float(np.clip(t, 0.0, 1.0)) * (long_hz - short_hz)


def _layout(spec: ModeSpec) -> tuple[str, list[tuple[float, float]]] | None:
    """Return the colour family and each scan's ``(offset_ms, span_ms)`` per line.

    Offsets are from the line index the decoders use (the leading edge of
    the sync pulse). RGB scans are listed in R, G, B order; PD as Y0, Cr,
    Cb, Y1; Robot 36 as Y, C. The decoders in ``core/decoder.py`` read
    the same windows.
    """
    decoder = _PIXEL_DECODERS.get(spec.name)
    sync, porch, line = spec.sync_pulse_ms, spec.sync_porch_ms, spec.line_time_ms
    if decoder is _decode_martin_rgb or decoder is _decode_pasokon_rgb:
        scan = (line - sync - 4 * porch) / 3
        first = sync + porch
        offs = [first + k * (scan + porch) for k in range(3)]
        if decoder is _decode_martin_rgb:  # G, B, R on air
            offs = [offs[2], offs[0], offs[1]]
        return "rgb", [(o, scan) for o in offs]
    if decoder is _decode_scottie_rgb:
        scan = (line - sync - 3 * porch) / 3
        return "rgb", [(sync + porch, scan), (-(2 * scan + porch), scan), (-scan, scan)]
    if decoder is _decode_wraase_rgb:
        scan = (line - sync - porch) / 3
        return "rgb", [(sync + porch + k * scan, scan) for k in range(3)]
    if decoder is _decode_pd:
        ch = (line - sync - porch) / 4
        return "pd", [(sync + porch + k * ch, ch) for k in range(4)]
    if decoder is _decode_robot36:
        return "robot", [
            (robot36_dsp.Y_OFFSET_MS, robot36_dsp.Y_SCAN_MS),
            (robot36_dsp.C_OFFSET_MS, robot36_dsp.C_SCAN_MS),
        ]
    return None


def _scan_planes(
    inst: NDArray, fs: int, starts: NDArray, offset_ms: float, span_ms: float, width: int
) -> NDArray:
    """Read one scan of every line as an unclipped float plane in byte units."""
    idx = _pixel_windows(fs, starts, offset_ms, span_ms, width, _PIXEL_SHARE, inst.size)
    return _byte_units(np.median(inst[idx], axis=-1))


def _pixel_windows(fs: int, starts: NDArray, offset_ms: float, span_ms: float, width: int,
                   share: float, size: int) -> NDArray:
    """Return sample indices for the central fraction ``share`` of each pixel.

    At sample rate ``fs`` (Hz), each scan begins ``offset_ms`` milliseconds after
    the line start in ``starts`` (samples) and spans ``span_ms`` milliseconds across
    ``width`` pixels. The result has shape ``(lines, width, samples_per_window)``
    with indices clipped to the ``size`` samples in the buffer.
    """
    pixel = span_ms / 1000.0 * fs / width
    length = max(1, int(round(share * pixel)))
    centres = starts[:, None] + offset_ms / 1000.0 * fs + (np.arange(width) + 0.5) * pixel
    first = np.round(centres - length / 2.0).astype(np.int64)
    return np.asarray(np.clip(first[..., None] + np.arange(length), 0, size - 1))


def _byte_units(freq: NDArray) -> NDArray:
    """Convert ``freq`` in Hz to floats with black at 0 and white at 255.

    Return values extend up to ``_CLAMP`` units beyond either endpoint.
    """
    scale = 255.0 / (SSTV_WHITE_HZ - SSTV_BLACK_HZ)
    return np.asarray(np.clip((freq - SSTV_BLACK_HZ) * scale, -_CLAMP, 255.0 + _CLAMP))


def _read_planes(
    steps: NDArray, inst: NDArray, fs: int, starts: NDArray, scans: list[tuple[float, float]],
    width: int, snr: float,
) -> list[tuple[NDArray, NDArray]]:
    """Return a pair of pixel values and signal powers for each scan across all lines.

    ``steps`` contains complex phase steps and ``inst`` their frequencies in Hz at
    sample rate ``fs`` (Hz). Each entry in ``scans`` specifies the offset from line
    ``starts`` (sample indices) and duration, both in milliseconds. Each output
    plane has ``width`` pixels per row. The image SNR ``snr`` in dB and local power
    determine the mix of average and median frequencies in byte units.
    """
    totals = [steps[_pixel_windows(fs, starts, o, span, width, 1.0, steps.size)].sum(axis=-1)
              for o, span in scans]
    usual = max(float(np.mean([np.abs(t).mean() for t in totals])), 1e-30)
    out = []
    for total, (o, span) in zip(totals, scans, strict=True):
        power = np.abs(total)
        local = snr + 10.0 * np.log10(np.maximum(power / usual, 1e-12))
        share = np.clip(
            (_MEDIAN_ABOVE_DB - local) / (_MEDIAN_ABOVE_DB - _AVERAGE_BELOW_DB), 0.0, 1.0
        )
        average = _byte_units(step_frequency(total, fs))
        median = _scan_planes(inst, fs, starts, o, span, width)
        out.append((share * average + (1.0 - share) * median, power))
    return out


def _relative_noise(powers: list[NDArray]) -> NDArray:
    """Estimate relative noise variance at each pixel from the scan power planes in ``powers``.

    Return the mean of the bounded median-to-pixel power ratios across scans,
    normalised to a mean of one in each row.
    """
    rel = np.mean([
        np.clip(np.median(p, axis=1, keepdims=True) / np.maximum(p, 1e-30), *_TRUST_LIMITS)
        for p in powers
    ], axis=0)
    return np.asarray(rel / rel.mean(axis=1, keepdims=True))


def _vertical_ratio(x: NDArray) -> NDArray:
    """How much each row disagrees with both neighbours, relative to the image.

    A burst or a mistimed line disagrees with the rows above and below; a
    horizontal edge disagrees with only one of them. Per pixel, take the
    smaller of the two one-sided differences, allowing a pixel of diagonal
    slack, then the row median (``_row_disagreement``).
    """
    level = _row_disagreement(x)
    floor = _NOISE_ROW_LEVEL.get(x.shape[-1], 1.73) * _noise_level(x)
    return level / max(float(np.median(level)), floor, 1e-9)


def _row_disagreement(x: NDArray) -> NDArray:
    """Each row's median disagreement with its rows above and below, in
    byte units: per pixel, the smaller of the two one-sided differences
    (a pixel of diagonal slack), summed over planes."""
    rows = x.shape[0]
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    mid = p[1:-1, 1:-1]

    def side(dy: int) -> NDArray:
        cands = [np.abs(mid - p[1 + dy : 1 + dy + rows, 1 + dx : 1 + dx + x.shape[1]]).sum(-1)
                 for dx in (-1, 0, 1)]
        return np.min(cands, axis=0)

    r = np.minimum(side(-1), side(1))
    return np.median(r.reshape(rows, -1), axis=1)


def _noise_level(x: NDArray) -> float:
    """The image-wide noise level of planes ``x`` from vertical second
    differences, since lines carry independent noise."""
    d = x[2:] - 2.0 * x[1:-1] + x[:-2]
    return float(np.median(np.abs(d))) * 1.4826 / np.sqrt(6.0) + 1e-3


def _row_sigma(x: NDArray, vertical: bool = False) -> NDArray:
    """Return the noise level of each row of planes ``x`` (rows, cols, channels).

    The image-wide level comes from vertical second differences, since
    lines carry independent noise. A row's relative level comes from
    horizontal differences, which a horizontal edge does not raise.
    """
    if x.shape[0] < 3:
        return np.full(x.shape[0], 1.0)
    level = _noise_level(x)
    rough = np.median(np.abs(np.diff(x, axis=1)).reshape(x.shape[0], -1), axis=1)
    ratio = rough / (float(np.median(rough)) + 1e-9)
    if vertical:
        ratio = np.maximum(ratio, _vertical_ratio(x))
    return np.asarray(level * np.where(ratio > _ROW_GATE, ratio, 1.0))


def _box(a: NDArray, r: int) -> NDArray:
    return np.asarray(ndimage.uniform_filter(a, size=2 * r + 1, mode="reflect"))


def _nlm(
    x: NDArray,
    sigma: NDArray,
    h: float,
    cancelled: Cancel,
    *,
    search: int | tuple[int, int] = _SEARCH,
    guide: NDArray | None = None,
    floor: float = 1.0,
    noise: NDArray | None = None,
) -> NDArray | None:
    """Non-local means over planes ``x`` (rows, cols, channels).

    ``sigma`` is the noise level of each row. Patches are compared on
    ``guide`` (default ``x``). Each pixel's weight falls with patch
    distance beyond the expected noise and with the noise of its row,
    times its own in ``noise`` (``_relative_noise``) if given.
    Return ``None`` if cancelled.
    """
    g = x if guide is None else guide
    rows, cols, _ = x.shape
    sy, sx = (search, search) if isinstance(search, int) else search
    s = max(sy, sx)
    var = np.repeat((sigma**2)[:, None], cols, axis=1)
    if noise is not None:
        var = var * noise
    var_patch = _box(var, _PATCH)
    px = np.pad(x, ((s, s), (s, s), (0, 0)), mode="reflect")
    pg = np.pad(g, ((s, s), (s, s), (0, 0)), mode="reflect")
    pv = np.pad(var, s, mode="reflect")
    num = np.zeros_like(x)
    den = np.zeros((rows, cols))
    for dy in range(-sy, sy + 1):
        if cancelled():
            return None
        for dx in range(-sx, sx + 1):
            win = (slice(s + dy, s + dy + rows), slice(s + dx, s + dx + cols))
            dist = _box(((g - pg[win]) ** 2).sum(axis=-1), _PATCH) / g.shape[-1]
            vq = pv[win]
            expected = var_patch + _box(vq, _PATCH)
            w = np.exp(-np.maximum(dist - floor * expected, 0.0) / (h * h * expected / 2.0)) / vq
            num += w[..., None] * px[win]
            den += w
    return num / den[..., None]


def _pair_shift(a: NDArray, b: NDArray) -> float | None:
    """Where ``a``'s edges sit relative to ``b``'s, in pixels (positive:
    to the right), or ``None`` when they do not correlate well enough."""
    m = _ALIGN_MAX_PX
    cors = []
    for lag in range(-m, m + 1):
        aa = a[:, max(0, lag) : a.shape[1] + min(0, lag)]
        bb = b[:, max(0, -lag) : b.shape[1] + min(0, -lag)]
        den = float(np.sqrt((aa**2).sum() * (bb**2).sum()))
        cors.append(float((aa * bb).sum()) / den if den > 0 else 0.0)
    k = int(np.argmax(cors))
    if k in (0, 2 * m):
        return None
    far = max(c for i, c in enumerate(cors) if abs(i - k) >= 2)
    if cors[k] - far < _ALIGN_MIN_PEAK:
        return None
    y0, y1, y2 = cors[k - 1], cors[k], cors[k + 1]
    den = y0 - 2 * y1 + y2
    return (k - m) + (0.5 * (y0 - y2) / den if den < 0 else 0.0)


def _scan_shifts(x: NDArray) -> NDArray:
    """Each colour's horizontal offset in pixels from the middle one.

    ``x`` holds R, G, B planes ``(rows, cols, 3)``. Vertical edges are where
    a misplaced scan shows, so the planes' horizontal gradient magnitudes
    (a red edge on grey rises in red and falls in green) are correlated
    pair by pair over lags up to ``_ALIGN_MAX_PX``, each peak refined to a
    fraction of a pixel. The three positions follow by least squares and
    are given from the middle colour's, so only a colour that is off
    moves. All zero when fewer than two pairs correlate.
    """
    # Noise is independent from line to line, edges run down many lines.
    g = np.abs(np.diff(ndimage.uniform_filter1d(x, _ALIGN_ROWS, axis=0, mode="nearest"), axis=1))
    g = g - g.mean(axis=(0, 1))
    rows, rhs = [], []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = _pair_shift(g[..., i], g[..., j])
        if d is not None:
            row = np.zeros(3)
            row[i], row[j] = 1.0, -1.0
            rows.append(row)
            rhs.append(d)
    if len(rows) < 2:
        return np.zeros(3)
    a = np.vstack([*rows, np.ones(3)])  # positions sum to zero
    pos = np.linalg.lstsq(a, np.array([*rhs, 0.0]), rcond=None)[0]
    return pos - np.median(pos)


def _repair_scans(x: NDArray) -> tuple[NDArray, NDArray]:
    """Rebuild single colour scans that a burst or fade spoiled.

    ``x`` holds R, G, B planes ``(rows, cols, 3)``; each colour of a line
    comes from its own scan, sent at a different time, so a static crash
    or a fade often spoils one colour of a line and not the others. Such a
    scan is rebuilt from the same colour's nearest good rows; the other two
    colours of the line keep their own detail. (Borrowing their
    line-to-line change, scaled by a fit on nearby lines, gained nothing.)
    Return the repaired planes and the ``(rows, 3)`` mask of rebuilt
    scans.
    """
    rows = x.shape[0]
    bad = np.zeros((rows, 3), dtype=bool)
    if rows < 5:
        return x, bad
    ratio = np.stack([_vertical_ratio(x[..., c : c + 1]) for c in range(3)], axis=1)
    level = np.stack([_row_disagreement(x[..., c : c + 1]) for c in range(3)], axis=1)
    for c in range(3):
        others = np.delete(ratio, c, axis=1).max(axis=1)
        bad[:, c] = ((ratio[:, c] > _SCAN_GATE) & (ratio[:, c] > _SCAN_SPECIFIC * others)
                     & (level[:, c] >= _SCAN_MIN_UNITS))
    if not bad.any():
        return x, bad
    out = x.copy()
    idx = np.arange(rows)
    for c in range(3):
        good = ~bad[:, c]
        if good.sum() < 2:
            continue
        for r in np.flatnonzero(bad[:, c]):
            up, dn = idx[:r][good[:r]], idx[r + 1 :][good[r + 1 :]]
            u = up[-1] if up.size else dn[0]
            d = dn[0] if dn.size else up[-1]
            w = 0.5 if u == d else (r - u) / (d - u)
            out[r, :, c] = (1 - w) * x[u, :, c] + w * x[d, :, c]
    return out, bad


def _denoise_rgb(planes: NDArray, cancelled: Cancel, vertical: bool = False,
                 rebuilt: NDArray | None = None, sharpen: float = 0.0,
                 noise: NDArray | None = None) -> NDArray | None:
    """Denoise R, G, B planes in a luma / colour-difference basis.

    ``rebuilt`` marks rows with a scan ``_repair_scans`` rebuilt: an
    estimate, so they count as ``_SCAN_DISTRUST`` times noisier and the
    rows around them do not copy its errors. ``noise`` is each pixel's
    relative noise (``_relative_noise``).
    """
    x = planes @ _OPPONENT.T
    luma, chroma = x[..., :1], x[..., 1:]
    s_luma = _row_sigma(luma, vertical)
    s_chroma = _row_sigma(chroma, vertical)
    if rebuilt is not None and rebuilt.any():
        s_luma = np.where(rebuilt, s_luma * _SCAN_DISTRUST, s_luma)
        s_chroma = np.where(rebuilt, s_chroma * _SCAN_DISTRUST, s_chroma)
    y = _nlm(luma, s_luma, _LUMA_H, cancelled, floor=_LUMA_FLOOR, noise=noise)
    # Compare colour patches on luma too, scaled to the colour noise level.
    scale = float(np.median(s_chroma) / np.median(s_luma))
    guide = np.concatenate([luma * scale, chroma], axis=-1)
    c = _nlm(chroma, s_chroma, _CHROMA_H, cancelled, guide=guide, floor=_CHROMA_FLOOR,
             noise=noise)
    if y is None or c is None:
        return None
    y = _sharpen(luma, y, sharpen)
    c = _despot(c, s_chroma)
    c = _restore_saturation(chroma, c, s_chroma, _SAT_RGB)
    return np.asarray(np.concatenate([y, c], axis=-1) @ _OPPONENT)


def _sharpen_amount(snr_db: float) -> float:
    """``_UNSHARP`` up to ``_UNSHARP_FULL_DB``, falling to 0 at
    ``_UNSHARP_NONE_DB``: a near-noiseless signal has little blur to undo,
    and sharpening it only overshoots (-8 dB PSNR on a clean Martin M1)."""
    t = (_UNSHARP_NONE_DB - snr_db) / (_UNSHARP_NONE_DB - _UNSHARP_FULL_DB)
    return _UNSHARP * float(np.clip(t, 0.0, 1.0))


def _sharpen(raw: NDArray, smooth: NDArray, amount: float) -> NDArray:
    """Sharpen denoised luma ``smooth`` (rows, cols, 1) at its edges; the
    noisy ``raw`` gives the noise level smoothing left behind."""
    out = smooth
    if amount > 0:
        blur = ndimage.gaussian_filter1d(out, _UNSHARP_SIGMA, axis=1, mode="nearest")
        detail = out - blur
        if _UNSHARP_GATE > 0:
            # Only at edges well above the noise left after smoothing.
            noise = 1.4826 * float(np.median(np.abs(raw - smooth))) + 1e-6
            step = np.abs(ndimage.sobel(blur[..., 0], axis=1))[..., None] / 4.0
            gate = np.clip((step - _UNSHARP_GATE * noise) / (_UNSHARP_GATE * noise), 0.0, 1.0)
            detail = detail * gate
        out = out + amount * detail
    return out


def _despot(c: NDArray, sigma: NDArray) -> NDArray:
    """Replace isolated colour spots with their neighbourhood's median.

    ``c`` holds colour-difference planes ``(rows, cols, k)`` around 0 and
    ``sigma`` each row's colour noise. Smoothing cannot average away a
    spot with no similar patch nearby (an FM click in a colour scan), and
    a saturated spot reads as picture content.
    """
    if _DESPOT <= 0:
        return c
    med = ndimage.median_filter(c, size=(5, 5, 1), mode="nearest")
    dev = np.sqrt(((c - med) ** 2).sum(-1))
    spot = dev > _DESPOT * sigma[:, None] * np.sqrt(c.shape[-1])
    return np.where(spot[..., None], med, c)


def _restore_saturation(noisy: NDArray, clean: NDArray, sigma: NDArray,
                        setting: tuple[float, float]) -> NDArray:
    """Give denoised colour planes back the strength smoothing took.

    ``noisy`` and ``clean`` are colour-difference planes ``(rows, cols, k)``
    before and after denoising, ``sigma`` each row's noise level and
    ``setting`` one of ``_SAT_RGB``, ``_SAT_YCC``. Over each
    neighbourhood, the noisy planes' energy less the noise's is the colour
    really there; ``clean`` is scaled up towards it.
    """
    if not _SAT_RESTORE:
        return clean
    margin, max_gain = setting
    k = noisy.shape[-1]
    e_noisy = _box((noisy**2).sum(-1), _SAT_WINDOW // 2)
    e_noise = margin * k * np.repeat((sigma**2)[:, None], noisy.shape[1], axis=1)
    e_clean = _box((clean**2).sum(-1), _SAT_WINDOW // 2)
    want = np.maximum(e_noisy - e_noise, 0.0)
    gain = np.sqrt(want / np.maximum(e_clean, 1e-6))
    gain = np.clip(gain, 1.0, max_gain)
    return clean * gain[..., None]


def _denoise_ycc(
    y: NDArray, cr: NDArray, cb: NDArray, cancelled: Cancel, vertical: bool = False,
    centre: float = 128.0, sharpen: float = 0.0,
    noise: tuple[NDArray, NDArray] | None = None,
) -> tuple[NDArray, NDArray, NDArray] | None:
    """Denoise a full-height luma plane and half-height Cr, Cb planes
    (colour differences around ``centre``). ``noise`` is the relative
    noise of the luma pixels and of the colour pixels (``_relative_noise``)."""
    ny, nc = noise if noise is not None else (None, None)
    yd = _nlm(y[..., None], _row_sigma(y[..., None], vertical), _LUMA_H, cancelled,
              floor=_LUMA_FLOOR, noise=ny)
    c = np.stack([cr, cb], axis=-1)
    s_c = _row_sigma(c, vertical)
    cd = _nlm(c, s_c, _CHROMA_H, cancelled, search=_HALF_CHROMA_SEARCH, floor=_CHROMA_FLOOR,
              noise=nc)
    if yd is None or cd is None:
        return None
    yd = _sharpen(y[..., None], yd, sharpen)
    cd = centre + _despot(cd - centre, s_c)
    cd = centre + _restore_saturation(c - centre, cd - centre, s_c, _SAT_YCC)
    return yd[..., 0], cd[..., 0], cd[..., 1]


def _rows2(c: NDArray, rows: int) -> NDArray:
    """Repeat each chroma row for two image rows (the decoders' upsampling)."""
    return np.repeat(c, 2, axis=0)[:rows]


def demodulate(
    audio: NDArray, fs: int, spec: ModeSpec, starts: list[int], offset_hz: float, snr_db: float
) -> tuple[float, NDArray[np.float64]]:
    """Return the image's SNR and its frequency track for ``restore_image``.

    The SNR is measured over the image's own sync pulses, falling back to
    ``snr_db`` and then 0 dB; the demodulator bandwidth follows it.
    """
    snr, steps = _demodulate_steps(audio, fs, spec, starts, offset_hz, snr_db)
    return snr, step_frequency(steps, fs)


def _demodulate_steps(
    audio: NDArray, fs: int, spec: ModeSpec, starts: list[int], offset_hz: float, snr_db: float
) -> tuple[float, NDArray[np.complex128]]:
    """Return the image SNR in dB and complex phase steps for the raw ``audio``.

    Measure sync pulses for mode ``spec`` at line ``starts`` in samples, using sample
    rate ``fs`` (Hz) and tuning correction ``offset_hz`` (Hz). If measurement fails,
    use ``snr_db`` or 0 dB if neither estimate is finite.

    Raise ``ValueError`` for nonpositive sample rates, invalid lowpass cutoffs,
    or audio with more or fewer than one dimension.
    """
    measured = image_snr(audio, fs, spec, starts, offset_hz)
    snr = measured if np.isfinite(measured) else snr_db
    if not np.isfinite(snr):
        snr = 0.0
    steps = baseband_steps(
        audio, fs, bandwidth_hz=restore_bandwidth(snr, spec), offset_hz=offset_hz
    )
    return float(snr), steps


def _picture_reads(
    audio: NDArray, fs: int, spec: ModeSpec, got: ScanReads, offset_hz: float
) -> list[tuple[NDArray, NDArray]]:
    """Read the scans of ``got`` again with the wider lowpass the picture is made from.

    Return each scan's pixel values and signal powers. ``got`` keeps the narrower reads that the models were trained on.
    """
    widen = np.interp(_luma_pixel_ms(spec), (_SHORT_PIXEL_MS, _LONG_PIXEL_MS), _PICTURE_WIDEN)
    bandwidth = min(_PICTURE_MAX_HZ, float(widen) * restore_bandwidth(got.snr, spec))
    steps = baseband_steps(audio, fs, bandwidth_hz=bandwidth, offset_hz=offset_hz)
    return _read_planes(steps, step_frequency(steps, fs), fs, got.starts, list(got.scans),
                        spec.width, got.snr)


def _with_grain(smooth: NDArray, raw: NDArray, noise: NDArray, vertical: bool) -> NDArray:
    """Put ``_KEEP_GRAIN`` of what smoothing took from ``raw`` back into ``smooth``.

    Both are (rows, cols, channels). Rows noisier than the image and pixels
    read in a fade (``noise``, ``_relative_noise``) get less back, so bursts
    and FM clicks stay smoothed.
    """
    sigma = _row_sigma(raw, vertical)
    row = np.minimum(np.median(sigma) / sigma, 1.0) ** 2
    share = _KEEP_GRAIN * row[:, None] * np.minimum(1.0 / noise, 1.0)
    return np.asarray(smooth + share[..., None] * (raw - smooth))


def _steer_starts(
    audio: NDArray,
    fs: int,
    spec: ModeSpec,
    starts: NDArray,
    family: str,
    planes: list[NDArray],
    inst: NDArray,
    snr: float,
) -> NDArray | None:
    """Line starts moved by LineNet, or ``None`` when no model ships."""
    from open_sstv.ml import linenet

    if linenet.load_weights() is None:
        return None
    env = linenet.envelope(audio, fs)
    feats = linenet.line_features(inst, env, fs, spec, starts, family, planes, snr)
    out = linenet.steer(feats)
    if out is None:
        return None
    return starts + out.dt_ms / 1000.0 * fs


@dataclass(frozen=True, slots=True)
class ScanReads:
    """Scan timing and pixel measurements before denoising.

    ``family`` identifies the mode family. After line steering, ``starts`` contains
    line positions in samples. After colour alignment, ``scans`` contains each
    scan's ``(offset_ms, span_ms)`` in ``_layout`` order. In the same order,
    ``planes`` contains pixel values in byte units and ``powers`` contains signal
    power per pixel. ``inst`` is the frequency track in Hz and ``snr`` is the
    image SNR in dB.
    """

    family: str
    scans: tuple[tuple[float, float], ...]
    starts: NDArray[np.float64]
    inst: NDArray[np.float64]
    planes: tuple[NDArray, ...]
    powers: tuple[NDArray, ...]
    snr: float


def read_scans(
    audio: NDArray,
    fs: int,
    spec: ModeSpec,
    starts: list[int],
    offset_hz: float,
    snr_db: float,
    *,
    steer: bool = False,
) -> ScanReads | None:
    """Demodulate one image and read its scans (``restore_image`` before denoising).

    ``None`` if the mode has no layout or there are fewer than two lines.
    """
    layout = _layout(spec)
    if layout is None or len(starts) < 2:
        return None
    family, scans = layout
    snr, steps = _demodulate_steps(audio, fs, spec, starts, offset_hz, snr_db)
    inst = step_frequency(steps, fs)
    s = np.asarray(starts, dtype=np.float64)
    if steer:
        medians = [_scan_planes(inst, fs, s, o, span, spec.width) for o, span in scans]
        shifted = _steer_starts(audio, fs, spec, s, family, medians, inst, snr)
        if shifted is not None:
            s = shifted
    read = _read_planes(steps, inst, fs, s, scans, spec.width, snr)
    if family == "rgb" and _ALIGN and len(starts) >= _ALIGN_MIN_LINES:
        # A colour that is off is re-read at its own time, not resampled.
        shifts = _scan_shifts(np.stack([p for p, _ in read], axis=-1))
        moved = [abs(px) >= _ALIGN_MIN_PX for px in shifts]
        scans = [(o + px * span / spec.width, span) if m else (o, span)
                 for (o, span), px, m in zip(scans, shifts, moved, strict=True)]
        if any(moved):
            read = _read_planes(steps, inst, fs, s, scans, spec.width, snr)
    planes, powers = zip(*read, strict=True)
    return ScanReads(family, tuple(scans), s, inst, planes, powers, snr)


def restore_image(
    audio: NDArray,
    fs: int,
    spec: ModeSpec,
    starts: list[int],
    offset_hz: float,
    snr_db: float,
    *,
    cancel: Cancel | None = None,
    row_check: bool = True,
    steer: bool = False,
    reads: list[ScanReads] | None = None,
    sharp: bool = True,
) -> NDArray[np.uint8] | None:
    """Decode and denoise the lines of one image.

    ``audio`` contains mono samples at ``fs`` Hz; ``starts`` gives the
    sample index of successive lines of ``spec``, the first on an even
    image row. ``offset_hz`` is the tuning offset and ``snr_db`` the
    fallback SNR (2500 Hz) for when the sync pulses cannot be measured.

    Return RGB rows ``(lines × rows_per_line, width, 3)``, or ``None`` if
    the mode has no layout, there are fewer than two lines, or ``cancel``
    returns true. With ``row_check`` (the default), rows that disagree with
    both neighbours count as noisier, so the denoiser rebuilds them more
    from the rows around them. With ``steer``, LineNet (``open_sstv.ml``)
    moves each line's start to where its picture sits, which on multipath
    channels is the stronger path rather than the first; without shipped
    weights it does nothing. ``reads``, when given, gets the ``ScanReads``
    the picture was made from (for ``ml.audio_planes``). ``sharp`` (the
    default) reads the picture with a wider lowpass and keeps some of its
    grain, for viewing; without it, the picture is smoother, as the text
    models were trained on.
    """
    cancelled: Cancel = cancel or (lambda: False)
    got = read_scans(audio, fs, spec, starts, offset_hz, snr_db, steer=steer)
    if got is None:
        return None
    if reads is not None:
        reads.append(got)
    if not sharp:
        return smooth_picture(got, spec, cancel=cancel, row_check=row_check)
    planes, powers = list(got.planes), list(got.powers)
    # The colour scans of Robot 36 and PD stay at the narrower cutoff.
    colour = {"rgb": (), "pd": (1, 2)}.get(got.family, (1,))
    for i, (plane, power) in enumerate(_picture_reads(audio, fs, spec, got, offset_hz)):
        if i not in colour:
            planes[i], powers[i] = plane, power
    return _compose(got, spec, planes, powers, cancelled, row_check, sharp=True)


def smooth_picture(
    got: ScanReads, spec: ModeSpec, *, cancel: Cancel | None = None, row_check: bool = True
) -> NDArray[np.uint8] | None:
    """Make the smoother picture the text models were trained on from ``got``.

    ``cancel`` and ``row_check`` are as in ``restore_image``.
    """
    return _compose(got, spec, list(got.planes), list(got.powers), cancel or (lambda: False),
                    row_check, sharp=False)


def _compose(
    got: ScanReads, spec: ModeSpec, planes: list[NDArray], powers: list[NDArray],
    cancelled: Cancel, row_check: bool, sharp: bool,
) -> NDArray[np.uint8] | None:
    """Denoise ``planes`` (signal powers ``powers``) and return RGB rows; keep grain if ``sharp``."""
    family, snr = got.family, got.snr
    if family == "rgb":
        stacked = np.stack(planes, axis=-1)
        rebuilt = None
        if row_check and _SCAN_REPAIR:
            stacked, bad = _repair_scans(stacked)
            rebuilt = bad.any(axis=1)
        rgb = _denoise_rgb(stacked, cancelled, row_check, rebuilt, _sharpen_amount(snr),
                           _relative_noise(powers))
        if rgb is not None and sharp:
            rgb = _with_grain(rgb, stacked, _relative_noise(powers), row_check)
    else:
        if family == "pd":
            y0, cr, cb, y1 = planes
            y = np.stack([y0, y1], axis=1).reshape(-1, spec.width)
            p0, pr, pb, p1 = powers
            py = np.stack([p0, p1], axis=1).reshape(-1, spec.width)
            coef = (1.402, 0.344136, 0.714136, 1.772)  # JPEG / PIL full range
            centre = 128.0
        else:  # Robot 36: Y every line, Cr on even lines, Cb on odd
            y, chroma = planes
            cr, cb = chroma[0::2], chroma[1::2]
            py, pc = powers
            pr, pb = pc[0::2], pc[1::2]
            coef = (1.40, 0.33, 0.71, 1.78)  # slowrx (``robot36_dsp.ycbcr_to_rgb``)
            centre = 127.5
        if cb.shape[0] < cr.shape[0]:  # odd line count: last Cr row has no Cb partner
            fill = cb[-1:] if cb.shape[0] else np.full_like(cr[:1], centre)
            cb = np.concatenate([cb, fill])
            pb = np.concatenate([pb, pr[-1:]])
        noise = (_relative_noise([py]), _relative_noise([pr, pb]))
        ycc = _denoise_ycc(y, cr, cb, cancelled, row_check, centre, _sharpen_amount(snr), noise)
        if ycc is None:
            return None
        yd, crd, cbd = ycc
        if sharp:  # Luma only: the half-height colour is noisier and adds no sharpness.
            yd = _with_grain(yd[..., None], y[..., None], noise[0], row_check)[..., 0]
        rows = yd.shape[0]
        crd, cbd = _rows2(crd, rows) - centre, _rows2(cbd, rows) - centre
        rgb = np.stack(
            [yd + coef[0] * crd, yd - coef[1] * cbd - coef[2] * crd, yd + coef[3] * cbd],
            axis=-1,
        )
    if rgb is None:
        return None
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


__all__ = [
    "ScanReads", "demodulate", "image_snr", "read_scans", "restore_bandwidth", "restore_image",
    "smooth_picture",
]
