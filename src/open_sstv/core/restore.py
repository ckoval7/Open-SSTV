# SPDX-License-Identifier: GPL-3.0-or-later
"""Noise reduction for images decoded from a whole recording.

The per-pixel demodulator is already close to what one pixel's worth of
audio can deliver, so the remaining gain comes from the picture itself:
neighbouring pixels, rows and colour channels are correlated, while the
noise is not. ``restore_image`` decodes the lines of one image and
removes noise before any value is clipped:

1. Measure SNR across the image's own sync pulses. A VIS header can be
   10 dB stronger or weaker than the image that follows it.
2. Demodulate with a lowpass chosen for denoising. It is wider than the
   live decoder's (``demod_bandwidth_for_snr``) on good signals, because
   the noise it admits is removed afterwards and the edges it keeps are not.
3. Read each channel scan as unclipped floats (the median frequency over
   the central 60 % of each pixel, in byte units). Clipping before
   averaging biases noisy pixels towards mid-grey.
4. Run non-local means on luma and colour-difference planes, with
   stronger smoothing for colour. Each row carries its own noise level,
   so lines hit by a static burst are rebuilt from cleaner neighbours.
5. Convert to RGB and clip.

On the exact line grid this raises PSNR against the source by about
6 dB from 5 to 20 dB SNR and 3-4 dB from -5 to 0 dB, compared with the
live decoder's pixel path (``scripts/weak_signal_bench.py`` noise model).
"""
from __future__ import annotations

from collections.abc import Callable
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
    baseband_frequency,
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

#: Share of each pixel window read by the median, centred (as ``sample_pixels``).
_PIXEL_SHARE = 0.6

#: Plane values outside black-white are kept up to this many byte units
#: so averaging stays unbiased, but FM clicks are capped.
_CLAMP = 64.0

#: Non-local means: search radius and patch radius in pixels, and the
#: filtering strength relative to the noise level for luma and colour.
_SEARCH = 5
_PATCH = 1
_LUMA_H = 0.8
_CHROMA_H = 1.5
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
    span = span_ms / 1000.0 * fs
    pixel = span / width
    length = max(1, int(round(_PIXEL_SHARE * pixel)))
    centres = starts[:, None] + offset_ms / 1000.0 * fs + (np.arange(width) + 0.5) * pixel
    first = np.round(centres - length / 2.0).astype(np.int64)
    idx = np.clip(first[..., None] + np.arange(length), 0, inst.size - 1)
    freq = np.median(inst[idx], axis=-1)
    scale = 255.0 / (SSTV_WHITE_HZ - SSTV_BLACK_HZ)
    return np.asarray(np.clip((freq - SSTV_BLACK_HZ) * scale, -_CLAMP, 255.0 + _CLAMP))


def _vertical_ratio(x: NDArray) -> NDArray:
    """How much each row disagrees with both neighbours, relative to the image.

    A burst or a mistimed line disagrees with the rows above and below; a
    horizontal edge disagrees with only one of them. Per pixel, take the
    smaller of the two one-sided differences, allowing a pixel of diagonal
    slack, then the row median.
    """
    rows = x.shape[0]
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    mid = p[1:-1, 1:-1]

    def side(dy: int) -> NDArray:
        cands = [np.abs(mid - p[1 + dy : 1 + dy + rows, 1 + dx : 1 + dx + x.shape[1]]).sum(-1)
                 for dx in (-1, 0, 1)]
        return np.min(cands, axis=0)

    r = np.minimum(side(-1), side(1))
    level = np.median(r.reshape(rows, -1), axis=1)
    floor = _NOISE_ROW_LEVEL.get(x.shape[-1], 1.73) * _noise_level(x)
    return level / max(float(np.median(level)), floor, 1e-9)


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
) -> NDArray | None:
    """Non-local means over planes ``x`` (rows, cols, channels).

    ``sigma`` is the noise level of each row. Patches are compared on
    ``guide`` (default ``x``). Each pixel's weight falls with patch
    distance beyond the expected noise and with the noise of its row.
    Return ``None`` if cancelled.
    """
    g = x if guide is None else guide
    rows, cols, _ = x.shape
    sy, sx = (search, search) if isinstance(search, int) else search
    s = max(sy, sx)
    var = np.repeat((sigma**2)[:, None], cols, axis=1)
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
            w = np.exp(-np.maximum(dist - expected, 0.0) / (h * h * expected / 2.0)) / vq
            num += w[..., None] * px[win]
            den += w
    return num / den[..., None]


def _denoise_rgb(planes: NDArray, cancelled: Cancel, vertical: bool = False) -> NDArray | None:
    """Denoise R, G, B planes in a luma / colour-difference basis."""
    x = planes @ _OPPONENT.T
    luma, chroma = x[..., :1], x[..., 1:]
    s_luma = _row_sigma(luma, vertical)
    s_chroma = _row_sigma(chroma, vertical)
    y = _nlm(luma, s_luma, _LUMA_H, cancelled)
    # Compare colour patches on luma too, scaled to the colour noise level.
    scale = float(np.median(s_chroma) / np.median(s_luma))
    guide = np.concatenate([luma * scale, chroma], axis=-1)
    c = _nlm(chroma, s_chroma, _CHROMA_H, cancelled, guide=guide)
    if y is None or c is None:
        return None
    return np.asarray(np.concatenate([y, c], axis=-1) @ _OPPONENT)


def _denoise_ycc(
    y: NDArray, cr: NDArray, cb: NDArray, cancelled: Cancel, vertical: bool = False
) -> tuple[NDArray, NDArray, NDArray] | None:
    """Denoise a full-height luma plane and half-height Cr, Cb planes."""
    yd = _nlm(y[..., None], _row_sigma(y[..., None], vertical), _LUMA_H, cancelled)
    c = np.stack([cr, cb], axis=-1)
    cd = _nlm(c, _row_sigma(c, vertical), _CHROMA_H, cancelled, search=_HALF_CHROMA_SEARCH)
    if yd is None or cd is None:
        return None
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
    measured = image_snr(audio, fs, spec, starts, offset_hz)
    snr = measured if np.isfinite(measured) else snr_db
    if not np.isfinite(snr):
        snr = 0.0
    inst = baseband_frequency(
        audio, fs, bandwidth_hz=restore_bandwidth(snr, spec), offset_hz=offset_hz
    )
    return float(snr), inst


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
    weights it does nothing.
    """
    cancelled: Cancel = cancel or (lambda: False)
    layout = _layout(spec)
    if layout is None or len(starts) < 2:
        return None
    family, scans = layout
    snr, inst = demodulate(audio, fs, spec, starts, offset_hz, snr_db)
    s = np.asarray(starts, dtype=np.float64)
    planes = [_scan_planes(inst, fs, s, o, span, spec.width) for o, span in scans]
    if steer:
        shifted = _steer_starts(audio, fs, spec, s, family, planes, inst, snr)
        if shifted is not None:
            s = shifted
            planes = [_scan_planes(inst, fs, s, o, span, spec.width) for o, span in scans]
    if family == "rgb":
        rgb = _denoise_rgb(np.stack(planes, axis=-1), cancelled, row_check)
    else:
        if family == "pd":
            y0, cr, cb, y1 = planes
            y = np.stack([y0, y1], axis=1).reshape(-1, spec.width)
            coef = (1.402, 0.344136, 0.714136, 1.772)  # JPEG / PIL full range
            centre = 128.0
        else:  # Robot 36: Y every line, Cr on even lines, Cb on odd
            y, chroma = planes
            cr, cb = chroma[0::2], chroma[1::2]
            coef = (1.40, 0.33, 0.71, 1.78)  # slowrx (``robot36_dsp.ycbcr_to_rgb``)
            centre = 127.5
        if cb.shape[0] < cr.shape[0]:  # odd line count: last Cr row has no Cb partner
            fill = cb[-1:] if cb.shape[0] else np.full_like(cr[:1], centre)
            cb = np.concatenate([cb, fill])
        ycc = _denoise_ycc(y, cr, cb, cancelled, row_check)
        if ycc is None:
            return None
        yd, crd, cbd = ycc
        rows = yd.shape[0]
        crd, cbd = _rows2(crd, rows) - centre, _rows2(cbd, rows) - centre
        rgb = np.stack(
            [yd + coef[0] * crd, yd - coef[1] * cbd - coef[2] * crd, yd + coef[3] * cbd],
            axis=-1,
        )
    if rgb is None:
        return None
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


__all__ = ["demodulate", "image_snr", "restore_bandwidth", "restore_image"]
