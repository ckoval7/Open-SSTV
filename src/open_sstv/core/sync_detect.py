# SPDX-License-Identifier: GPL-3.0-or-later
"""Identify the mode and first line from sync pulses when the VIS header is missing.

After a mid-transmission start, noise, or a fade, the 1200 Hz sync
pulse on each line can still provide timing. ``detect_line_sync`` uses
the pulse period to identify the mode and returns the position of the
first line. This allows decoding without a header (MMSSTV and
QSSTV call this "auto start by sync").

Algorithm
---------

1. Decimate bandpassed audio to 6 kHz. For each tuning offset and distinct
   sync/porch shape, compute matched-filter scores as in ``sync_tracker.sync_score``.
   Correlate long syncs in 5 ms chunks and retain the maximum score per 1 ms.
2. **Fold** each mode's scores at its line period. For each phase ``φ``,
   average the scores at ``φ + k·P`` across lines ``k``. Sync pulses align
   at one phase while noise and image content average out. Search ±0.3 %
   around the nominal period to allow for sound-card clock error (slant).
3. Rank modes by fold contrast, the peak height above the median in score
   units. The highest-contrast fold must reach a z-score of ``MIN_FOLD_Z``,
   with higher thresholds for short folds (``_FEW_LINES_Z``).
   Prefer a mode at an integer submultiple of that period if it retains
   nearly as much contrast (Robot 36 at 150 ms and Scottie DX at about 7 × 150 ms).
   The peak phase and period locate each sync. Refine the phase at full
   sample rate and measure tuning offset and SNR from the sync tone.
4. Start at the earliest detected sync (``_first_line``) to exclude audio
   before the transmission. Robot 36 lines alternate Cr and Cb. Use the
   separator tone after luma to identify even lines (``_robot36_even_phase``).

Sync alone cannot distinguish modes with identical sync shapes and line
periods (Martin M1/M3, M2/M4, Scottie S1/S3, S2/S4). Use the taller mode
in each pair.

Public API
----------
detect_line_sync(filtered, fs, *, min_lines=MIN_LINES, deep=False) -> SyncLock | None
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import gcd
from typing import TYPE_CHECKING

import numpy as np
from scipy import signal

from open_sstv.core.demod import SSTV_BLACK_HZ, SSTV_SYNC_HZ, analytic_signal
from open_sstv.core.modes import MODE_TABLE, Mode
from open_sstv.core.sync_tracker import sync_score
from open_sstv.core.vis import _bandpass_power, _bandpass_response

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from open_sstv.core.modes import ModeSpec

#: Search rate for audio bandlimited to 2.5 kHz. Phase refinement uses
#: the full sample rate.
_DETECT_FS: int = 6000

#: Fewest lines that must fit in the buffer before a mode is considered.
MIN_LINES: int = 8

#: Minimum peak height above the fold median in units of scaled median
#: absolute deviation. Noise alone peaks around 4–6 across all modes,
#: periods, offsets, and phases.
MIN_FOLD_Z: float = 8.0

#: Short folds need higher thresholds because noise peaks vary more.
#: On air, 9–11 line Scottie DX folds of noise reached z 8–13.
#: Use the first matching ``(max lines, z)``, then ``MIN_FOLD_Z`` above
#: the last. Real signals at −3 dB SNR still clear it: Scottie DX and
#: Pasokon P7 score 12.6–14.5, Scottie S1 14–15, Martin M1 16–21.
_FEW_LINES_Z: tuple[tuple[int, float], ...] = ((15, 12.5), (30, 10.0))


def _min_fold_z(n_lines: int) -> float:
    """Return the minimum peak z-score for a fold of ``n_lines``."""
    for max_lines, z in _FEW_LINES_Z:
        if n_lines <= max_lines:
            return z
    return MIN_FOLD_Z


#: Line-period search, as a fraction of the nominal period.
_PERIOD_SPAN: float = 0.003
_PERIOD_STEPS: int = 13

#: Tuning offsets tried (Hz): a 4.9 ms Martin sync loses ~70 % of its
#: matched-filter energy at 120 Hz off, so on-frequency alone is not
#: enough for a mistuned signal. 60 Hz steps leave at most 30 Hz off
#: anywhere in ±150 Hz: under ~25 % loss even for a 9 ms Scottie sync
#: (at 40 Hz off it lost enough to fall behind a wrong mode).
_OFFSETS_HZ: tuple[float, ...] = (0.0, 60.0, -60.0, 120.0, -120.0)

#: Longest stretch of a sync pulse correlated coherently (see
#: ``_ScoreBank.track``).
_SYNC_CHUNK_MS: float = 5.0

#: Prefer the shorter period if it falls within this fractional tolerance
#: of 1/m of the leading period (m ≥ 2) and retains this share of its contrast.
_HARMONIC_TOL: float = 0.01
_HARMONIC_KEEP: float = 0.7

#: SNR reference bandwidth (Hz), as ``vis.SNR_REF_BANDWIDTH_HZ``.
_SNR_REF_BANDWIDTH_HZ: float = 2500.0

#: Robot 36 separator tones by parity, start time relative to sync
#: (sync 9 + porch 3 + Y 88 ms), and duration.
_R36_EVEN_HZ: float = 1500.0
_R36_ODD_HZ: float = 2300.0
_R36_SEP_AT_MS: float = 100.0
_R36_SEP_MS: float = 4.5


@dataclass(frozen=True, slots=True)
class SyncLock:
    """Store the mode and timing measured from line sync.

    ``first_sync`` is the sample index of the first image sync in the input
    buffer. ``period`` is the measured line period in samples.
    ``offset_hz`` is the sync tone's tuning offset, or the best coarse
    trial if measurement fails. ``snr_db`` is the SNR in 2500 Hz, or NaN
    if unavailable. ``lines`` counts the lines in the fold. ``z`` measures
    peak height above the median in units of scaled median absolute deviation.
    """

    mode: Mode
    first_sync: float
    period: float
    offset_hz: float
    lines: int
    z: float
    snr_db: float = float("nan")


def _candidate_modes() -> list[ModeSpec]:
    """Return the tallest mode for each distinct (sync, porch, period) combination."""
    best: dict[tuple[float, float, float], ModeSpec] = {}
    for spec in MODE_TABLE.values():
        key = (spec.sync_pulse_ms, spec.sync_porch_ms, spec.line_time_ms)
        if key not in best or spec.height > best[key].height:
            best[key] = spec
    return list(best.values())


def _abs2(z: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Compute ``|z|²`` directly to avoid the square root in ``np.abs``."""
    return np.asarray(z.real * z.real + z.imag * z.imag)


class _ScoreBank:
    """Share 1200 and 1500 Hz running sums across sync shapes at one tuning offset.

    Scoring follows ``sync_tracker.sync_score`` with separate correlations
    for chunks of sync pulses longer than ``_SYNC_CHUNK_MS``.
    """

    def __init__(self, analytic: NDArray, fs: int, offset_hz: float) -> None:
        w = 2.0 * np.pi * np.arange(analytic.size) / fs
        self._fs = fs
        self._sync = np.concatenate(
            ([0j], np.cumsum(analytic * np.exp(-1j * (SSTV_SYNC_HZ + offset_hz) * w)))
        )
        self._porch = np.concatenate(
            ([0j], np.cumsum(analytic * np.exp(-1j * (SSTV_BLACK_HZ + offset_hz) * w)))
        )
        self._energy = np.concatenate(([0.0], np.cumsum(np.abs(analytic) ** 2)))

    def track(self, sync_ms: float, porch_ms: float) -> NDArray:
        """Score each possible sync start and keep the maximum per 1 ms interval."""
        ts = max(1, int(round(sync_ms / 1000.0 * self._fs)))
        tp = max(1, int(round(porch_ms / 1000.0 * self._fs)))
        size = self._energy.size - 1
        out = np.zeros(size)
        n = size - ts - tp + 1
        if n > 0:
            # Long syncs are correlated in chunks of at most
            # ``_SYNC_CHUNK_MS`` whose energies add: the same score for a
            # clean tone, but a 30 Hz tuning error (half a trial step)
            # costs ~7 % instead of ~75 % over PD's 20 ms pulse, enough
            # for Scottie DX's shorter template to win on PD 90 audio.
            chunks = max(1, int(np.ceil(sync_ms / _SYNC_CHUNK_MS)))
            edges = np.round(np.linspace(0, ts, chunks + 1)).astype(int)
            # Use slices and re² + im² to limit the cost per shape and offset.
            sync, porch = self._sync, self._porch
            a = np.zeros(n)
            for c0, c1 in zip(edges[:-1], edges[1:], strict=True):
                a += _abs2(sync[c1 : c1 + n] - sync[c0 : c0 + n]) / (c1 - c0)
            a += _abs2(porch[ts + tp : ts + tp + n] - porch[ts : ts + n]) / tp
            e = self._energy[ts + tp : ts + tp + n] - self._energy[:n]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[:n] = np.clip(np.nan_to_num(np.where(e > 0, a / e, 0.0)), 0, 1)
        step = self._fs // 1000
        m = size // step
        return out[: m * step].reshape(m, step).max(axis=1)


def _fold(track: NDArray, period_ms: float, n_lines: int) -> NDArray:
    """Average one period by phase using ``profile[φ] = mean_k track[φ + round(k·period)]``."""
    width = int(np.ceil(period_ms))
    starts = np.round(np.arange(n_lines) * period_ms).astype(int)
    idx = np.arange(width)[:, None] + starts[None, :]
    return np.asarray(track[np.minimum(idx, track.size - 1)].mean(axis=1))


def _fold_stats(profile: NDArray) -> tuple[float, float, int]:
    """Return ``(z, contrast, phase)`` for the fold peak.

    Both z and contrast measure height above the median. The former uses
    scaled median absolute deviation and the latter uses score units.
    """
    med = float(np.median(profile))
    mad = float(np.median(np.abs(profile - med))) * 1.4826
    i = int(np.argmax(profile))
    contrast = float(profile[i]) - med
    return contrast / (mad + 1e-12), contrast, i


def _n_lines(track: NDArray, period_ms: float) -> int:
    return int((track.size - np.ceil(period_ms)) // period_ms) + 1


#: Deep search (``detect_line_sync(deep=True)``) folds every line in the
#: buffer, so the period must hold to about a millisecond across the
#: whole span: 100 ppm smears a 256-line Martin fold by 11 ms. It searches
#: the same ±0.3 % as the short fold in steps that keep the fold within
#: ``_DEEP_SMEAR_MS`` of the true sync on every line.
_DEEP_SMEAR_MS: float = 1.0

#: Lowest z a deep fold must reach. The deep search tries hundreds of
#: periods per mode, so noise peaks higher than in a short fold. Calibrated
#: on noise and on image audio from every mode (see ``tests/core/test_deep_search.py``).
DEEP_MIN_Z: float = 9.0


def _deep_fold(
    track: NDArray, nominal_ms: float, min_lines: int
) -> tuple[float, float, int, float, int] | None:
    """Find the line period with the highest fold contrast across the full track.

    ``track`` contains one sync score per millisecond. Search within
    ±3000 ppm of the line period ``nominal_ms`` in ms. Return
    ``(z, contrast, phase_ms, period_ms, n_lines)`` or ``None`` if fewer
    than ``min_lines`` lines fit. ``z`` is the peak contrast in scaled
    median absolute deviations.
    """
    p = nominal_ms
    n = _n_lines(track, p * (1.0 + _PERIOD_SPAN))
    if n < min_lines:
        return None
    nb = max(1, int(round(np.sqrt(n))))
    n_blocks = -(-n // nb)
    # Steps that keep line k within ±_DEEP_SMEAR_MS / 2 of the true sync
    # for every k in a block (coarse) or in the fold (fine).
    d_coarse = _DEEP_SMEAR_MS / (nb * p)
    d_fine = _DEEP_SMEAR_MS / (n * p)
    coarse = np.arange(-_PERIOD_SPAN, _PERIOD_SPAN + d_coarse / 2, d_coarse)
    fine = np.arange(-_PERIOD_SPAN, _PERIOD_SPAN + d_fine / 2, d_fine)
    width = int(np.ceil(p))
    k_mid = (np.arange(n_blocks) * nb + (np.minimum(nb, n - np.arange(n_blocks) * nb) - 1) / 2.0)
    # Largest shift a fine period can need from its nearest coarse period.
    shift_max = int(np.ceil(float(k_mid[-1]) * p * d_coarse / 2.0)) + 1
    med = float(np.median(track))
    pad = shift_max + width
    padded = np.concatenate((np.full(pad, med), track, np.full(pad + width, med)))
    n_phases = width + 2 * shift_max
    # A row of ``lines`` is the audio around one line start.
    lines = np.lib.stride_tricks.sliding_window_view(padded, n_phases)
    # profiles[b, c, φ]: block b folded at coarse period c, with phases
    # φ ∈ [−shift_max, width + shift_max) so that shifted profiles stay in range.
    profiles = np.empty((n_blocks, coarse.size, n_phases))
    for b in range(n_blocks):
        k = np.arange(b * nb, min(n, (b + 1) * nb))
        starts = np.round(np.outer(1.0 + coarse, k) * p).astype(int)
        profiles[b] = lines[starts + pad - shift_max].sum(axis=1)
    nearest = np.clip(np.round((fine + _PERIOD_SPAN) / d_coarse).astype(int), 0, coarse.size - 1)
    shifts = np.round(np.outer(fine - coarse[nearest], k_mid) * p).astype(int)
    # Each fine period: Σ_b profiles[b, nearest, shift_max + shift_b + φ].
    # Add one block at a time: indexing them all at once took over 500 MB.
    folds = np.zeros((fine.size, width))
    for b in range(n_blocks):
        shifted = np.lib.stride_tricks.sliding_window_view(profiles[b], width, axis=1)
        folds += shifted[nearest, shift_max + shifts[:, b]]
    folds /= n
    med_f = np.median(folds, axis=1)
    peak = folds.argmax(axis=1)
    contrast = folds[np.arange(fine.size), peak] - med_f
    best = int(np.argmax(contrast))
    mad = float(np.median(np.abs(folds[best] - med_f[best]))) * 1.4826
    z = float(contrast[best] / (mad + 1e-12))
    return z, float(contrast[best]), int(peak[best]), p * (1.0 + float(fine[best])), n


def _deep_mode_best(
    spec: ModeSpec,
    nominal: float,
    track: Callable[[ModeSpec, float], NDArray],
    min_lines: int,
) -> tuple[float, float, ModeSpec, float, float, int, int] | None:
    """Find the best period, phase, and tuning offset for mode ``spec``.

    ``nominal`` is the line period in ms. ``track(spec, offset_hz)``
    returns one sync score per millisecond at the given offset in Hz.
    Return ``(z, contrast, spec, offset_hz, period_ms, phase_ms, n_lines)``
    or ``None`` if fewer than ``min_lines`` lines fit.
    """
    # Fold each offset on its own. The maximum across offsets adds the
    # noise of the wrong offsets to every line: a Scottie S1 at -60 Hz
    # folded to z 14 alone but 7.8 in the maximum, below DEEP_MIN_Z.
    best: tuple[float, float, ModeSpec, float, float, int, int] | None = None
    for off in _OFFSETS_HZ:
        res = _deep_fold(track(spec, off), nominal, min_lines)
        if res is None:
            return None
        z, contrast, phase, period, n_lines = res
        if best is None or contrast > best[1]:
            best = (z, contrast, spec, off, period, phase, n_lines)
    return best


def detect_line_sync(
    filtered: NDArray, fs: int, *, min_lines: int = MIN_LINES, deep: bool = False
) -> SyncLock | None:
    """Identify the mode and line timing from repeated sync pulses.

    Pass mono ``filtered`` audio from ``dsp_utils.sstv_bandpass`` at ``fs`` Hz.
    Allow ``min_lines`` + 1 lines of the slowest mode (9.5 s by default).
    Set ``deep=True`` for long recordings to refine the period across
    the full buffer. In deep mode, ``first_sync`` marks the phase of the
    line grid and may precede the transmission.

    Return a ``SyncLock`` or ``None`` for invalid or insufficient audio,
    low fold significance, or a tone outside the allowed tuning range.
    """
    arr = np.asarray(filtered)
    if arr.ndim != 1 or fs < 1000 or arr.size == 0:
        return None
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    g = gcd(int(fs), _DETECT_FS)
    dec = signal.resample_poly(arr, _DETECT_FS // g, int(fs) // g).astype(np.float64)
    total_ms = dec.size * 1000.0 / _DETECT_FS
    candidates = _candidate_modes()
    # Include every mode before comparing folds. With too few lines for
    # slow modes, Pasokon P7 can match P3 at half its period. The decoder
    # retains enough audio to include the first lines after this delay.
    if total_ms < (min_lines + 1) * max(s.line_time_ms for s in candidates):
        return None
    analytic = analytic_signal(dec)
    # One offset's running sums at a time: they are large, the tracks small.
    shapes = {(s.sync_pulse_ms, s.sync_porch_ms) for s in candidates}
    tracks: dict[tuple[float, float, float], NDArray] = {}
    for trial in _OFFSETS_HZ:
        bank = _ScoreBank(analytic, _DETECT_FS, trial)
        for shape in shapes:
            tracks[(*shape, trial)] = bank.track(*shape)
        del bank

    def track(spec: ModeSpec, off: float) -> NDArray:
        return tracks[(spec.sync_pulse_ms, spec.sync_porch_ms, off)]

    # Choose each mode's offset at its nominal period, then hold the
    # offset fixed during the period search (slant).
    found: list[tuple[float, float, ModeSpec, float, float, int, int]] = []
    for spec in candidates:
        nominal = spec.line_time_ms
        if deep:
            deep_best = _deep_mode_best(spec, nominal, track, min_lines)
            if deep_best is not None:
                found.append(deep_best)
            continue
        off = max(
            _OFFSETS_HZ,
            key=lambda o: _fold_stats(
                _fold(track(spec, o), nominal, _n_lines(track(spec, o), nominal))
            )[1],
        )
        tr = track(spec, off)
        mode_best: tuple[float, float, ModeSpec, float, float, int, int] | None = None
        for eps in np.linspace(-_PERIOD_SPAN, _PERIOD_SPAN, _PERIOD_STEPS):
            period = nominal * (1.0 + eps)
            n_lines = _n_lines(tr, period)
            if n_lines < min_lines:
                continue
            z, contrast, phase = _fold_stats(_fold(tr, period, n_lines))
            if mode_best is None or contrast > mode_best[1]:
                mode_best = (z, contrast, spec, off, period, phase, n_lines)
        if mode_best is not None:
            found.append(mode_best)
    if not found:
        return None
    # Rank by contrast before testing z. On a strong Scottie S1 signal,
    # image structure limited z to 11 while Wraase SC2-180 passed at 23.
    # Wait for more lines if the highest-contrast fold falls short.
    best = max(found, key=lambda f: f[1])
    if best[0] < (DEEP_MIN_Z if deep else _min_fold_z(best[6])):
        return None
    # A longer period can align every mth pulse (Scottie DX is 7 × Robot 36).
    # The fundamental retains most of the contrast. Folding a long-period
    # signal at 1/m of its period retains only 1/m of the contrast.
    # Image structure can lower z at the fundamental. On a colour photo,
    # Robot 36 fell slightly below the threshold while Scottie DX passed.
    # Apply only the contrast and period checks to the shorter period.
    for cand in sorted(found, key=lambda f: f[4]):
        ratio = best[4] / cand[4]
        m = round(ratio)
        if (
            m >= 2
            and abs(ratio - m) < _HARMONIC_TOL * m
            and cand[1] >= _HARMONIC_KEEP * best[1]
        ):
            best = cand
            break

    z, _, spec, off, period_ms, phase_ms, n_lines = best
    # Per-line peaks are too weak for ``_first_line`` at deep-search SNRs;
    # ``deep_search`` finds the image's extent itself.
    first = 0 if deep else _first_line(track(spec, off), period_ms, phase_ms, n_lines)
    scale = fs / 1000.0
    line_period = float(period_ms * scale)
    first_sync = float((phase_ms + first * period_ms) * scale)
    # A 30 Hz trial error shifts phase by over half a cycle during a
    # 20 ms PD sync and can displace the fold peak. Refine the phase
    # with the measured tone before measuring again on the corrected grid.
    if deep:
        # The fold's period can be off by a few ppm, over a millisecond by
        # the end of a long image: enough to pull the sync tone windows
        # into the porch.
        first_sync, line_period = _refine_period(
            arr, fs, spec, off, first_sync, line_period
        )
    offset, _ = _measure_sync_tone(arr, fs, spec, first_sync, line_period, off)
    first_sync = _refine_phase(arr, fs, spec, offset, first_sync, line_period)
    if spec.name == Mode.ROBOT_36 and not _robot36_even_phase(
        arr, fs, first_sync, line_period, offset
    ):
        first_sync += line_period
    offset, snr_db = _measure_sync_tone(arr, fs, spec, first_sync, line_period, offset)
    # The tone at the sync positions must lie near the trial that
    # matched; further out it is not a sync tone but interference with a
    # line-like period (on air it pinned the offset at the search limit).
    if abs(offset - off) > _MAX_REFINE_HZ:
        return None
    return SyncLock(
        mode=spec.name,
        first_sync=first_sync,
        period=line_period,
        offset_hz=offset,
        lines=n_lines,
        z=z,
        snr_db=snr_db,
    )


#: Search radius around the coarse offset and noise measurement limits
#: in Hz before applying the offset. The noise band excludes the wide
#: main lobe of a short pulse.
_TONE_SEARCH_HZ: float = 70.0
_MAX_REFINE_HZ: float = 75.0
_NOISE_LOW_HZ: float = 1750.0
_NOISE_HIGH_HZ: float = 2350.0
#: Fewest samples per pulse worth a periodogram.
_MIN_TONE_SAMPLES: int = 32


def _noise_shape(window: NDArray, nfft: int, fs: int) -> NDArray:
    """Return the expected relative noise power in each real FFT bin.

    ``window`` contains the pulse weights, ``nfft`` is the even transform
    length, and ``fs`` is the sample rate in Hz. The reference is white
    noise through the SSTV bandpass with unit power at midband.
    """
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    response = _bandpass_response(freqs, fs)
    full = np.concatenate((response, response[-2:0:-1]))
    kernel = np.abs(np.fft.fft(window, nfft)) ** 2
    kernel /= kernel.sum()
    smoothed = np.real(np.fft.ifft(np.fft.fft(full) * np.fft.fft(kernel)))
    return np.asarray(np.maximum(smoothed[: freqs.size], 1e-6))


def _measure_sync_tone(
    arr: NDArray,
    fs: int,
    spec: ModeSpec,
    first: float,
    period: float,
    coarse_hz: float,
) -> tuple[float, float]:
    """Estimate tuning offset and SNR from the 1200 Hz sync pulses.

    ``arr`` contains bandpassed samples at ``fs`` Hz. ``spec`` sets the
    pulse duration. ``first`` and ``period`` give the first pulse position
    and line spacing in samples. ``coarse_hz`` is the initial offset in Hz.

    Return ``(offset_hz, snr_db)`` with SNR in a 2500 Hz bandwidth.
    An unavailable SNR is NaN. If the spectrum cannot be measured,
    the offset defaults to ``coarse_hz``.
    """
    pulse = int(round(spec.sync_pulse_ms / 1000.0 * fs))
    # Trim less off short pulses at low rates (a Martin sync is 39
    # samples at 8 kHz) so enough remain to measure.
    edge = min(int(round(0.0005 * fs)), max(0, (pulse - _MIN_TONE_SAMPLES) // 2))
    n = pulse - 2 * edge
    if n < _MIN_TONE_SAMPLES:
        return coarse_hz, float("nan")
    nfft = 1 << int(np.ceil(np.log2(n * 16)))
    window = np.hanning(n)
    psd = np.zeros(nfft // 2 + 1)
    count = 0
    k = 0
    while (start := int(round(first + k * period)) + edge) + n <= arr.size:
        if start >= 0:
            psd += np.abs(np.fft.rfft(arr[start : start + n] * window, nfft)) ** 2
            count += 1
        k += 1
    if count < 2:
        return coarse_hz, float("nan")
    psd /= count
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    near = np.flatnonzero(np.abs(freqs - (SSTV_SYNC_HZ + coarse_hz)) <= _TONE_SEARCH_HZ)
    noise_bins = (freqs > _NOISE_LOW_HZ + coarse_hz) & (freqs < _NOISE_HIGH_HZ + coarse_hz)
    if near.size < 3 or np.count_nonzero(noise_bins) < 8:
        return coarse_hz, float("nan")
    # The Hann main lobe of a pulse a few ms long spans ±500 Hz, and the
    # bandpass skirt below 1200 Hz falls steeply under it. Expected noise
    # in each bin is the filter's power response smoothed by the window's
    # spectrum: taking the highest bin over that sloped floor pulled the
    # offset 10–40 Hz up at −3 to −9 dB. Subtract that floor, then match
    # the window's lobe (the trimmed pulse is a steady tone) instead of
    # taking the highest bin.
    shape = _noise_shape(window, nfft, fs)
    # Hann periodogram scaling: white noise of variance σ² gives
    # 0.375·n·σ² per bin; a tone of power P puts (nfft/2)·0.375·n·P into
    # its positive-frequency bins. Each bin is the mean of ``count``
    # exponential periodogram bins, a gamma variable whose median sits at
    # about (1 − 1/(9·count))³ of the mean (ln 2 for one pulse, near 1 for
    # many; dividing by ln 2 regardless read the noise 1.6 dB high).
    per_bin = float(np.median(psd[noise_bins] / shape[noise_bins]))
    per_bin /= (1.0 - 1.0 / (9.0 * count)) ** 3
    excess = psd - per_bin * shape
    lobe_shape = np.abs(np.fft.rfft(window, nfft)) ** 2
    reach = min(lobe_shape.size - 1, int(np.ceil(2.0 * nfft / n)) + 1)
    kernel = np.concatenate((lobe_shape[reach:0:-1], lobe_shape[: reach + 1]))
    offsets = np.arange(-reach, reach + 1)

    def match(i: int) -> float:
        j = np.clip(i + offsets, 0, psd.size - 1)
        return float(np.dot(excess[j], kernel))

    scores = np.array([match(int(i)) for i in near])
    best = int(np.argmax(scores))
    i = int(near[best])
    tone_hz = float(freqs[i])
    if 0 < best < scores.size - 1:
        y0, y1, y2 = scores[best - 1 : best + 2]
        den = y0 - 2.0 * y1 + y2
        if den < 0:
            tone_hz += 0.5 * float(y0 - y2) / float(den) * float(freqs[1] - freqs[0])
    offset = tone_hz - SSTV_SYNC_HZ
    # Hann main lobe: ±2 bins of the unpadded transform.
    lobe = np.abs(freqs - tone_hz) <= 2.0 * fs / n
    lobe_energy = float(np.sum(excess[lobe]))
    if per_bin <= 0 or lobe_energy <= 0:
        return offset, float("nan")
    # Undo the bandpass skirt at the tone (−130 Hz puts it at 1070 Hz);
    # the noise is read mid-band, where the response is flat.
    lobe_energy /= _bandpass_power(tone_hz, fs)
    snr = lobe_energy * fs / (nfft * per_bin * _SNR_REF_BANDWIDTH_HZ)
    return offset, float(10.0 * np.log10(snr))


#: Phase refinement window either side of the fold's estimate: 2 ms
#: past the 1 ms pooling, plus half the sync, the furthest a mistuned
#: matched filter can pull the fold's peak.
_REFINE_MARGIN_MS: float = 2.0


def _refine_phase(
    arr: NDArray, fs: int, spec: ModeSpec, offset_hz: float, first: float, period: float
) -> float:
    """Refine ``first`` in samples at the full sample rate.

    Align the grid with the peak of ``sync_tracker.sync_score`` summed
    across lines. Each search extends ``_REFINE_MARGIN_MS`` plus half
    the sync duration on either side of the predicted sync.
    """
    half = int(round((_REFINE_MARGIN_MS + spec.sync_pulse_ms / 2.0) / 1000.0 * fs))
    tail = int(round((spec.sync_pulse_ms + spec.sync_porch_ms) / 1000.0 * fs)) + 1
    total = np.zeros(2 * half + 1)
    k = 0
    while True:
        centre = int(round(first + k * period))
        lo, hi = centre - half, centre + half + tail + 1
        if hi > arr.size:
            break
        if lo >= 0:
            score = sync_score(
                arr[lo:hi], fs, spec.sync_pulse_ms, spec.sync_porch_ms, offset_hz
            )
            total += score[: 2 * half + 1]
        k += 1
    if not total.any():
        return first
    return first - half + int(np.argmax(total))


def _refine_period(
    arr: NDArray, fs: int, spec: ModeSpec, offset_hz: float, first: float, period: float
) -> tuple[float, float]:
    """Refine the first pulse position and line period from two phase estimates.

    Pass bandpassed samples ``arr`` at ``fs`` Hz, mode ``spec``, and tuning
    offset ``offset_hz`` in Hz. Supply and receive ``(first, period)`` in
    samples. Return the inputs unchanged for too few lines or a correction
    outside the drift tolerance.
    """
    n = int((arr.size - first) // period)
    mid = n // 2
    if mid < MIN_LINES:
        return first, period
    split = int(first + mid * period - period / 2)
    head = _refine_phase(arr[:split], fs, spec, offset_hz, first, period)
    tail = split + _refine_phase(
        arr[split:], fs, spec, offset_hz, first + mid * period - split, period
    )
    refined = (tail - head) / mid
    if abs(refined / period - 1.0) > _DEEP_SMEAR_MS / (n * spec.line_time_ms) * 4:
        return first, period
    return float(head), float(refined)


def _first_line(track: NDArray, period_ms: float, phase_ms: int, n_lines: int) -> int:
    """Find the first pair of consecutive lines with detectable sync.

    The grid can extend into audio before the transmission. Each peak
    within ±1 ms must reach halfway from the track median to the median
    peak in the second half of the fold. Requiring two consecutive peaks
    limits a single noise spike to one extra row at the top of the image.
    """
    pos = phase_ms + np.round(np.arange(n_lines) * period_ms).astype(int)
    peaks = np.array([
        float(np.max(track[max(0, p - 1) : min(track.size, p + 2)])) for p in pos
    ])
    floor = float(np.median(track))
    typical = float(np.median(peaks[n_lines // 2 :]))
    if typical <= floor:
        return 0
    present = peaks >= floor + 0.5 * (typical - floor)
    for k in range(n_lines - 1):
        if present[k] and present[k + 1]:
            return k
    return 0


def _robot36_even_phase(
    arr: NDArray, fs: int, first: float, period: float, offset_hz: float
) -> bool:
    """Check whether the Robot 36 line with sync at sample ``first`` is even.

    After luma, even lines have a 1500 Hz separator and carry Cr. Odd
    lines have a 2300 Hz separator and carry Cb. Combine the separator
    energy differences across the buffer, alternating the sign by line
    parity relative to the first.
    """
    n = max(1, int(round(_R36_SEP_MS / 1000.0 * fs)))
    t = np.arange(n) / fs
    even_tone = np.exp(-2j * np.pi * (_R36_EVEN_HZ + offset_hz) * t)
    odd_tone = np.exp(-2j * np.pi * (_R36_ODD_HZ + offset_hz) * t)
    sep = _R36_SEP_AT_MS / 1000.0 * fs
    vote = 0.0
    k = 0
    while (start := int(round(first + k * period + sep))) + n <= arr.size:
        if start >= 0:
            seg = arr[start : start + n]
            e_even = abs(np.dot(seg, even_tone)) ** 2
            e_odd = abs(np.dot(seg, odd_tone)) ** 2
            d = (e_even - e_odd) / (e_even + e_odd + 1e-30)
            vote += d if k % 2 == 0 else -d
        k += 1
    return vote >= 0.0


__all__ = ["DEEP_MIN_Z", "MIN_FOLD_Z", "MIN_LINES", "SyncLock", "detect_line_sync"]
