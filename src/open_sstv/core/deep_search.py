# SPDX-License-Identifier: GPL-3.0-or-later
"""Decode complete and partial SSTV images from recorded audio.

Use ``deep_search`` for a full recording. It checks VIS headers and
searches the remaining audio for line sync. Each ``DeepImage`` includes
the decoded pixels, timing, and signal measurements.

Audio is filtered and converted to float64 in pieces, so memory use does
not grow with the length of the recording.

Public API
----------
deep_search(samples, fs, *, cancel=None, steer=False, station_ids=True,
            audio_planes=False) -> list[DeepImage]
DeepImage
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image

from open_sstv.core.decoder import _PIXEL_DECODERS, _sanitize_audio
from open_sstv.core.demod import baseband_frequency, demod_bandwidth_for_snr
from open_sstv.core.dsp_utils import sstv_bandpass as _bandpass
from open_sstv.core.modes import MODE_TABLE, Mode, ModeSpec, mode_from_vis
from open_sstv.core.restore import ScanReads, read_scans, smooth_picture
from open_sstv.core.station_id import StationId, find_station_ids
from open_sstv.core.sync import line0_sync_hint
from open_sstv.core.sync_detect import MIN_LINES, SyncLock, detect_line_sync
from open_sstv.core.sync_tracker import score_valid_len, sync_score, track_line_starts
from open_sstv.core.vis import detect_vis_afc

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from open_sstv.ml.audio_planes import AudioPlanes

_log = logging.getLogger(__name__)

#: Leader, break, leader and ten bits of a VIS header (s).
_VIS_S: float = 0.910
#: Audio kept either side of an image so the filters settle (s).
_MARGIN_S: float = 1.0
#: Longest stretch folded at once: just over the longest image (PD 290,
#: about 290 s). Longer gaps are searched in overlapping windows.
_WINDOW_S: float = 330.0
#: Audio filtered at once (s), and the overlap between header searches,
#: which must hold a whole header (``_VIS_S``).
_PIECE_S: float = 30.0
_HEADER_OVERLAP_S: float = 2.0
#: An image can run this much longer than nominal: slant is under 0.3 %.
_STRETCH: float = 1.02
#: Shortest gap worth a deep fold: the fold needs ``MIN_LINES`` + 1 lines
#: of the slowest mode (Scottie DX, 9.5 s).
_MIN_GAP_S: float = 10.0
#: Upper bound on the images returned from one recording.
_MAX_IMAGES: int = 16
#: Half-width of the window for each line's sync peak (s). The fold's
#: grid is within about 1 ms of every sync.
_PEAK_HALF_S: float = 0.0015
#: Rounds of ``_extent``'s threshold update, and the share of the mean
#: evidence inside the run that each line must exceed to extend it. A
#: quarter keeps most of a gradual fade: rows that are faint but readable
#: are worth more than a clean edge.
_EXTENT_ROUNDS: int = 3
_EXTENT_SHARE: float = 0.25
#: Lowest significance of an image's sync (``_extent``): the evidence
#: summed over its lines, in units of its noise. The best run in noise
#: alone reaches about 3, and interference on air reached 7. Real images
#: on air scored 11 and up.
MIN_SYNC_Z: float = 9.0
#: A header counts only if its first ``_CONFIRM_LINES`` lines carry sync
#: of at least ``_CONFIRM_Z``. On air, real headers at −8 dB scored 5.8
#: and up; false starts on noise and interference scored at most 3.3.
_CONFIRM_LINES: int = 64
_CONFIRM_Z: float = 4.5
#: Lines of noise that must precede or follow an image's sync before
#: its start or end counts as seen.
_EDGE_LINES: int = 2
#: A line count at most this fraction above a shorter mode's height
#: chooses that mode (``_choose_height``). The extent can run a few lines
#: long at low SNR.
_HEIGHT_TOL: float = 0.1

#: Line start for rows with no audio: far enough outside any buffer that
#: the pixel decoders leave the row neutral.
_NO_LINE: int = -(1 << 40)


@dataclass(frozen=True, slots=True)
class DeepImage:
    """Store a decoded image and its position in the recording.

    ``image`` contains the full frame with missing rows in black. ``mode``
    and ``vis_code`` identify the format. ``source`` records how the mode
    was identified (``"vis"`` for a header or ``"sync"`` for line sync).
    ``start_s`` is the time in seconds of the first decoded sync pulse.
    ``first_row`` is the zero-based line index and ``lines`` is the line
    count. Each PD line spans two display rows. ``complete`` indicates
    whether the decoded lines cover the frame.

    ``offset_hz`` is the tuning offset in Hz. ``snr_db`` is the SNR in a
    2500 Hz bandwidth, in dB (NaN if unavailable). ``sync_z`` is the
    significance of sync over the decoded interval.

    ``end_s`` is where the last decoded line ends, and ``station_ids`` the
    FSK and CW IDs read after the image (``core.station_id``). ``audio``
    holds the audio behind each pixel (``ml.audio_planes``) on the frame's
    grid, when ``deep_search`` was asked for it, and ``text_rgb`` the smoother
    copy of the image that TextNet reads better than ``image``.
    """

    image: Image.Image
    mode: Mode
    vis_code: int
    source: Literal["vis", "sync"]
    start_s: float
    first_row: int
    lines: int
    offset_hz: float
    snr_db: float
    sync_z: float
    end_s: float = float("nan")
    station_ids: tuple[StationId, ...] = ()
    audio: AudioPlanes | None = None
    text_rgb: NDArray[np.uint8] | None = None

    @property
    def complete(self) -> bool:
        """Return True if the decoded lines cover the frame from line zero."""
        return self.first_row == 0 and self.lines >= MODE_TABLE[self.mode].height


@dataclass(frozen=True, slots=True)
class _Vis:
    end: int
    mode: Mode
    code: int
    offset_hz: float
    snr_db: float


def deep_search(
    samples: NDArray,
    fs: int,
    *,
    cancel: threading.Event | None = None,
    steer: bool = False,
    station_ids: bool = True,
    audio_planes: bool = False,
) -> list[DeepImage]:
    """Decode up to 16 images and return them in order of first sync.

    Pass mono ``samples`` as a one-dimensional array and ``fs`` in Hz.
    Set the optional ``cancel`` event to stop after the current search
    step and keep any results. Images are drawn with the live decoder's
    pixel path. ``steer`` lets LineNet move line starts before
    the pixels are read. With ``station_ids`` (the default),
    the FSK and CW IDs after each image are read into
    ``DeepImage.station_ids``, and their audio is not searched for
    images. With ``audio_planes``, each image keeps the audio behind its
    pixels and a smoother copy of itself, for TextNet. Return an
    empty list for empty or multidimensional input,
    rates below 1000 Hz, or no detections.
    """
    arr = np.asarray(samples)
    if arr.ndim != 1 or arr.size == 0 or fs < 1000:
        return []
    arr = _finite(arr, fs)

    def cancelled() -> bool:
        return cancel is not None and cancel.is_set()

    found: list[DeepImage] = []
    covered: list[tuple[int, int]] = []
    # Image content can pass for a header; a real one is followed by sync.
    headers = [
        v for v in _all_vis(arr, fs, cancelled)
        if not cancelled() and _header_has_sync(arr, fs, v)
    ]
    for i, vis in enumerate(headers):
        if cancelled() or len(found) >= _MAX_IMAGES:
            return _ordered(found)
        # A station that restarts sends a header in the same timing; it
        # ends this image if the sync has not. A header in other timing
        # may be another station on top of this one, whose sync the
        # tracker cannot follow, so the extent alone ends the image.
        limit = arr.size
        timing = _siblings(MODE_TABLE[vis.mode])
        later = [h for h in headers[i + 1 :] if MODE_TABLE[h.mode] in timing]
        if later:
            limit = max(vis.end, later[0].end - int(_VIS_S * fs))
        got = _from_vis(arr, fs, vis, limit, cancelled, steer, audio_planes)
        if got is not None:
            found.append(got[0])
            covered.append(got[1])

    # Read the IDs after each image before searching the rest for images:
    # an ID's tones can pass for a few lines of sync.
    starts = [h.end - int(_VIS_S * fs) for h in headers]
    for i, (_, hi) in enumerate(list(covered)):
        stop = min([s for s in starts + [c[0] for c in covered] if s > hi], default=arr.size)
        found[i], span = _with_ids(found[i], arr, fs, hi, stop, station_ids)
        if span is not None:
            covered.append(span)

    gaps = _gaps(covered, arr.size)
    min_gap = int(_MIN_GAP_S * fs)
    while gaps and len(found) < _MAX_IMAGES and not cancelled():
        lo, hi = gaps.pop(0)
        if hi - lo < min_gap:
            continue
        got = _from_sync(arr, fs, lo, hi, cancelled, steer, audio_planes)
        if got is None:
            continue
        ilo, ihi = got[1]
        lo = max(lo, got[2])
        img, span = _with_ids(got[0], arr, fs, ihi, hi, station_ids)
        found.append(img)
        if span is not None:
            ihi = max(ihi, span[1])
        gaps[:0] = [(lo, max(lo, ilo)), (min(hi, ihi), hi)]
    return _ordered(found)


def _with_ids(
    img: DeepImage, arr: NDArray, fs: int, end: int, stop: int, read: bool
) -> tuple[DeepImage, tuple[int, int] | None]:
    """``img`` with ``end_s`` and the IDs between sample ``end`` and ``stop``, and their span."""
    ids = tuple(find_station_ids(arr, fs, after_s=end / fs, until_s=stop / fs)) if read else ()
    img = replace(img, end_s=end / fs, station_ids=ids)
    if not ids:
        return img, None
    return img, (int(ids[0].start_s * fs), int(ids[-1].end_s * fs) + 1)


def _ordered(found: list[DeepImage]) -> list[DeepImage]:
    return sorted(found, key=lambda d: d.start_s)


def _finite(arr: NDArray, fs: int) -> NDArray:
    """Return ``arr``, or a copy with NaN and infinite samples silenced if it has any."""
    step = int(_PIECE_S * fs)
    if all(np.isfinite(arr[i : i + step]).all() for i in range(0, arr.size, step)):
        return arr
    return _sanitize_audio(arr)


def _filtered(arr: NDArray, fs: int, lo: int, hi: int, offset_hz: float = 0.0) -> NDArray:
    """Return ``arr[lo:hi]`` bandpassed as if with the whole recording.

    The filter also sees ``_MARGIN_S`` of audio on either side, so the
    ends carry no transient. ``offset_hz`` shifts the passband.
    """
    margin = int(_MARGIN_S * fs)
    a, b = max(0, lo - margin), min(arr.size, hi + margin)
    return _bandpass(arr[a:b].astype(np.float64), fs, offset_hz)[lo - a : hi - a]


def _all_vis(arr: NDArray, fs: int, cancelled: Callable[[], bool]) -> list[_Vis]:
    """Return known VIS headers in time order from mono samples ``arr``.

    ``fs`` is the sample rate in Hz. Stop when ``cancelled()`` returns True.
    """
    out: list[_Vis] = []
    pos = 0
    keep = int(0.2 * fs)
    window = int(_PIECE_S * fs)
    step = window - int(_HEADER_OVERLAP_S * fs)
    while pos < arr.size and not cancelled():
        stop = min(arr.size, pos + window)
        vis = detect_vis_afc(_filtered(arr, fs, pos, stop), fs, weak_signal=True)
        if vis is None:
            if stop == arr.size:
                break
            pos += step
            continue
        mode = mode_from_vis(vis.code)
        if mode is None:
            # Allow a header that overlaps an unknown code's tail.
            pos += max(1, vis.end - keep)
            continue
        out.append(_Vis(pos + vis.end, mode, vis.code, vis.offset_hz, vis.snr_db))
        pos += vis.end
    return out


def _gaps(covered: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    """Return half-open sample intervals in ``[0, size)`` outside ``covered``."""
    out: list[tuple[int, int]] = []
    pos = 0
    for lo, hi in sorted(covered):
        if lo > pos:
            out.append((pos, lo))
        pos = max(pos, hi)
    if pos < size:
        out.append((pos, size))
    return out


def _line_peaks(score: NDArray, positions: NDArray, half: int) -> NDArray:
    """Return the peak of ``score`` within ``half`` samples of each of the ``positions``.

    Positions are sample indices. Empty windows have a peak of zero.
    """
    out = np.zeros(positions.size)
    for i, p in enumerate(positions):
        lo, hi = max(0, int(p) - half), min(score.size, int(p) + half + 1)
        if hi > lo:
            out[i] = float(score[lo:hi].max())
    return out


def _sync_evidence(
    score: NDArray, positions: NDArray, period: float, fs: int
) -> NDArray:
    """Return the sync peak at each line minus the peak half a period later.

    ``score`` contains sync scores at ``fs`` Hz. ``positions`` gives the
    expected pulse indices and ``period`` the line spacing, both in samples.
    """
    half = int(round(_PEAK_HALF_S * fs))
    reference = _line_peaks(score, positions + period / 2.0, half)
    return np.asarray(_line_peaks(score, positions, half) - reference)


def _extent(evidence: NDArray, *, anchored: bool) -> tuple[int, int, float] | None:
    """Find the interval with the largest sum of sync evidence above threshold.

    ``evidence`` contains one value per line. Set ``anchored`` to require
    a start at line zero. Return ``(start, stop, z)`` with an exclusive
    stop and sync significance ``z``, or ``None`` for no positive run.
    """
    if evidence.size == 0:
        return None
    lam = 0.0
    a = b = 0
    for _ in range(_EXTENT_ROUNDS):
        c = np.concatenate(([0.0], np.cumsum(evidence - lam)))
        if anchored:
            a, b = 0, int(np.argmax(c[1:])) + 1
        else:
            low = np.minimum.accumulate(c)
            b = int(np.argmax(c - low))
            a = int(np.argmin(c[: b + 1]))
        if b <= a:
            return None
        mean = float(np.mean(evidence[a:b]))
        if mean <= 0:
            return None
        lam = _EXTENT_SHARE * mean
    spread = 1.4826 * float(np.median(np.abs(evidence - np.median(evidence))))
    z = float(np.sum(evidence[a:b])) / ((spread + 1e-12) * np.sqrt(b - a))
    return a, b, z


def _siblings(spec: ModeSpec) -> list[ModeSpec]:
    """Return modes with the pulse, porch, and line durations in ``spec``, shortest first."""
    key = (spec.sync_pulse_ms, spec.sync_porch_ms, spec.line_time_ms)
    same = [
        s
        for s in MODE_TABLE.values()
        if (s.sync_pulse_ms, s.sync_porch_ms, s.line_time_ms) == key
    ]
    return sorted(same, key=lambda s: s.height)


def _choose_height(spec: ModeSpec, lines: int) -> ModeSpec:
    """Select a mode from the observed count of ``lines``.

    Return the shortest mode with the timing in ``spec`` that fits the
    count within 10 %, or ``spec`` if none fits.
    """
    for s in _siblings(spec):
        if lines <= s.height * (1.0 + _HEIGHT_TOL):
            return s
    return spec


def _render(
    audio: NDArray,
    fs: int,
    spec: ModeSpec,
    starts: list[int],
    first_row: int,
    offset_hz: float,
    snr_db: float,
    cancelled: Callable[[], bool],
    steer: bool = False,
    planes: bool = False,
) -> tuple[Image.Image, AudioPlanes | None, NDArray[np.uint8] | None] | None:
    """Return a full frame with black rows outside the decoded interval.

    ``audio`` contains mono samples at ``fs`` Hz. ``starts`` gives sample
    indices for successive lines of ``spec`` from zero-based ``first_row``.
    ``offset_hz`` is the tuning offset in Hz and ``snr_db`` the SNR in a
    2500 Hz bandwidth in dB. ``steer`` lets LineNet move the line starts.
    Return the frame and, with ``planes``, its audio planes
    (``ml.audio_planes``) and its smoother copy for TextNet on the frame's
    grid, else ``None`` for both.
    Return ``None`` if decoding fails, is cancelled, or the mode has no
    pixel decoder.
    """
    rows = spec.display_height // spec.height
    top = first_row * rows

    def framed(rgb: NDArray) -> NDArray[np.uint8]:
        frame = np.zeros((spec.display_height, spec.width, 3), dtype=np.uint8)
        frame[top : top + rgb.shape[0]] = rgb[: frame.shape[0] - top]
        return frame

    decoder = _PIXEL_DECODERS.get(spec.name)
    if decoder is None:
        return None
    got: ScanReads | None = None
    if planes or steer:
        got = read_scans(audio, fs, spec, starts, offset_hz, snr_db, steer=steer)
    if steer and got is not None:
        starts = [int(round(s)) for s in got.starts]
    inst = baseband_frequency(
        audio,
        fs,
        bandwidth_hz=demod_bandwidth_for_snr(snr_db, spec),
        offset_hz=offset_hz,
    )
    full = [_NO_LINE] * spec.height
    full[first_row : first_row + len(starts)] = starts
    decoded = decoder(inst, fs, spec, full)
    if decoded is None:
        return None
    image = np.array(decoded)
    image[:top] = 0
    image[top + len(starts) * rows :] = 0

    if not planes or got is None:
        return Image.fromarray(image), None, None
    from open_sstv.ml.audio_planes import audio_planes

    found = audio_planes(audio, fs, spec, got).shifted(spec.display_height, top)
    smooth = smooth_picture(got, spec, cancel=cancelled)
    if smooth is None:
        return None
    return Image.fromarray(image), found, framed(smooth)


def _vis_lines(
    arr: NDArray, fs: int, vis: _Vis, limit: int, n_lines: int
) -> tuple[NDArray, int, list[int], NDArray]:
    """Track up to ``n_lines`` sync pulses after header ``vis``.

    ``arr`` contains mono audio at ``fs`` Hz. Only include pulses starting
    before sample ``limit``. Return the audio segment, its starting index
    in ``arr``, pulse indices within the segment, and per-line evidence.
    """
    spec = MODE_TABLE[vis.mode]
    line = spec.line_time_ms / 1000.0 * fs
    lo = max(0, vis.end - int((_VIS_S + _MARGIN_S) * fs))
    longest = vis.end + int((n_lines + 1) * line * _STRETCH)
    hi = min(arr.size, min(limit, longest) + int(_MARGIN_S * fs))
    audio = arr[lo:hi].astype(np.float64)
    filt = _bandpass(audio, fs, vis.offset_hz)
    score = sync_score(filt, fs, spec.sync_pulse_ms, spec.sync_porch_ms, vis.offset_hz)
    valid = score_valid_len(filt.size, fs, spec.sync_pulse_ms, spec.sync_porch_ms)
    starts = track_line_starts(
        score,
        fs,
        line,
        n_lines,
        line0_sync_hint(spec, fs, vis.end - lo),
        refine=True,
        valid_len=valid,
    )
    starts = [s for s in starts if s < limit - lo]
    evidence = _sync_evidence(score, np.asarray(starts, dtype=float), line, fs)
    return audio, lo, starts, evidence


def _header_has_sync(arr: NDArray, fs: int, vis: _Vis) -> bool:
    """Return whether sync confirms header ``vis`` in mono samples ``arr`` at ``fs`` Hz."""
    spec = MODE_TABLE[vis.mode]
    n = min(_CONFIRM_LINES, spec.height)
    limit = vis.end + int((n + 2) * spec.line_time_ms / 1000.0 * fs)
    _, _, starts, evidence = _vis_lines(arr, fs, vis, min(arr.size, limit), n)
    if len(starts) < MIN_LINES:
        return False
    ext = _extent(evidence, anchored=True)
    ok = ext is not None and ext[2] >= _CONFIRM_Z
    if not ok:
        _log.debug("deep search: VIS %s at %.1f s has no line sync", vis.mode.value, vis.end / fs)
    return ok


def _from_vis(
    arr: NDArray,
    fs: int,
    vis: _Vis,
    limit: int,
    cancelled: Callable[[], bool],
    steer: bool = False,
    planes: bool = False,
) -> tuple[DeepImage, tuple[int, int]] | None:
    """Decode the image after header ``vis`` in mono samples ``arr`` at ``fs`` Hz.

    ``limit`` is the exclusive sample limit for line starts. ``cancelled``,
    ``steer`` and ``planes`` are passed to ``_render``. Return the image and
    its half-open sample range, or ``None`` for insufficient sync or a failed
    decode.
    """
    spec = MODE_TABLE[vis.mode]
    line = spec.line_time_ms / 1000.0 * fs
    audio, lo, starts, evidence = _vis_lines(arr, fs, vis, limit, spec.height)
    ext = _extent(evidence, anchored=True)
    # The header and the sync after it (``_header_has_sync``) already
    # show an image here, so its lines need only the header's bar, not
    # the higher one for sync found without a header.
    if ext is None or ext[1] < MIN_LINES or ext[2] < _CONFIRM_Z:
        return None
    starts = starts[: ext[1]]
    got = _render(
        audio, fs, spec, starts, 0, vis.offset_hz, vis.snr_db, cancelled, steer, planes
    )
    if got is None:
        return None
    image, aud, text_rgb = got
    _log.info(
        "deep search: %s from VIS at %.1f s, %d/%d lines (sync z=%.0f)",
        vis.mode.value, vis.end / fs, len(starts), spec.height, ext[2],
    )
    found = DeepImage(
        image=image,
        mode=vis.mode,
        vis_code=vis.code,
        source="vis",
        start_s=(lo + starts[0]) / fs,
        first_row=0,
        lines=len(starts),
        offset_hz=vis.offset_hz,
        snr_db=vis.snr_db,
        sync_z=ext[2],
        audio=aud,
        text_rgb=text_rgb,
    )
    return found, (vis.end - int(_VIS_S * fs), lo + int(starts[-1] + line))


def _find_lock(arr: NDArray, fs: int, lo: int, hi: int) -> SyncLock | None:
    """Fold ``arr[lo:hi]`` for line sync, with ``first_sync`` relative to ``lo``."""
    filtered = np.empty(hi - lo, dtype=np.float32)
    step = int(_PIECE_S * fs)
    for a in range(lo, hi, step):
        b = min(hi, a + step)
        filtered[a - lo : b - lo] = _filtered(arr, fs, a, b)
    return detect_line_sync(filtered, fs, deep=True)


def _grid_evidence(
    arr: NDArray, fs: int, spec: ModeSpec, offset_hz: float, positions: NDArray, period: float
) -> NDArray:
    """Return ``_sync_evidence`` at each of the sample ``positions`` in ``arr``."""
    n = max(1, int(_PIECE_S * fs / period))
    pad = int(period + _MARGIN_S * fs)
    out = []
    for i in range(0, positions.size, n):
        part = positions[i : i + n]
        lo = max(0, int(part[0]) - int(_MARGIN_S * fs))
        hi = min(arr.size, int(part[-1]) + pad)
        filt = _filtered(arr, fs, lo, hi, offset_hz)
        score = sync_score(filt, fs, spec.sync_pulse_ms, spec.sync_porch_ms, offset_hz)
        out.append(_sync_evidence(score, part - lo, period, fs))
    return np.concatenate(out)


def _from_sync(
    arr: NDArray,
    fs: int,
    lo: int,
    hi: int,
    cancelled: Callable[[], bool],
    steer: bool = False,
    planes: bool = False,
) -> tuple[DeepImage, tuple[int, int], int] | None:
    """Decode the first image found by line sync in the sample interval ``[lo, hi)``.

    Pass mono samples ``arr`` at ``fs`` Hz. ``steer`` and ``planes`` are
    passed to ``_render``. Return the image, its half-open sample range and
    the sample before which nothing is left to find, or ``None`` if
    ``cancelled()`` stops the search or no image decodes.
    """
    win = int(_WINDOW_S * fs)
    step = win // 2
    start = lo
    while not cancelled():
        stop = min(hi, start + win)
        lock = _find_lock(arr, fs, start, stop)
        if lock is not None:
            got = _from_lock(arr, fs, lo, hi, start, stop, lock, cancelled, steer, planes)
            if got is not None:
                # The windows before the last one held no image.
                return got[0], got[1], max(lo, start - step)
        if stop == hi:
            break
        start += step
    return None


def _from_lock(
    arr: NDArray,
    fs: int,
    lo: int,
    hi: int,
    start: int,
    stop: int,
    lock: SyncLock,
    cancelled: Callable[[], bool],
    steer: bool,
    planes: bool,
) -> tuple[DeepImage, tuple[int, int]] | None:
    """Decode the image behind ``lock``, found by folding ``arr[start:stop]``.

    The image must lie in ``[lo, hi)``. Return it and its half-open sample
    range, or ``None`` if its sync is too weak or it does not decode.
    """
    spec = MODE_TABLE[lock.mode]
    period = lock.period
    margin = int(_MARGIN_S * fs)
    # The image overlaps the folded window, so it starts and ends within
    # its own length of it.
    reach = int(spec.height * period * _STRETCH) + margin
    lo, hi = max(lo, start - reach), min(hi, stop + reach)
    # Every line of the lock's grid there, before the lock too. Line 0 is
    # even (Robot 36 Cr).
    first = start + lock.first_sync
    valid = score_valid_len(
        min(arr.size, hi + margin), fs, spec.sync_pulse_ms, spec.sync_porch_ms
    )
    k0 = int(np.ceil((lo - first) / period))
    k1 = int(np.floor((min(hi, valid) - period - first) / period)) + 1
    if spec.name == Mode.ROBOT_36 and k0 % 2:
        k0 += 1
    if k1 - k0 < MIN_LINES:
        return None
    positions = first + np.arange(k0, k1) * period
    ext = _extent(
        _grid_evidence(arr, fs, spec, lock.offset_hz, positions, period), anchored=False
    )
    if ext is None or ext[2] < MIN_SYNC_Z:
        return None
    a, b, sync_z = ext
    if spec.name == Mode.ROBOT_36:
        a -= a % 2
        b += (b - a) % 2
        b = min(b, positions.size)
    start_seen = a >= _EDGE_LINES
    end_seen = b <= positions.size - _EDGE_LINES
    if start_seen and end_seen:
        spec = _choose_height(spec, b - a)
    b = min(b, a + spec.height)
    n = b - a
    if n < MIN_LINES:
        return None
    # Sync alone cannot tell a recording that starts mid-image from one
    # that starts at the image and fades early. Open-SSTV saves its
    # recordings from the first line, so the lines go at the top.
    first_row = 0
    # Work on the image plus a margin, in its own coordinates.
    pad = int(period) + margin
    seg_lo = max(0, int(positions[a]) - pad)
    seg_hi = min(arr.size, int(positions[b - 1] + period) + pad)
    audio = arr[seg_lo:seg_hi].astype(np.float64)
    score = sync_score(
        _filtered(arr, fs, seg_lo, seg_hi, lock.offset_hz),
        fs, spec.sync_pulse_ms, spec.sync_porch_ms, lock.offset_hz,
    )
    valid = score_valid_len(audio.size, fs, spec.sync_pulse_ms, spec.sync_porch_ms)
    starts = track_line_starts(
        score, fs, period, n, float(positions[a] - seg_lo), refine=True, valid_len=valid
    )
    if not starts:
        return None
    got = _render(
        audio, fs, spec, starts, first_row, lock.offset_hz, lock.snr_db, cancelled,
        steer, planes,
    )
    if got is None:
        return None
    image, aud, text_rgb = got
    _log.info(
        "deep search: %s from line sync at %.1f s, rows %d–%d of %d "
        "(fold z=%.0f, sync z=%.0f, %+.0f Hz)",
        spec.name.value, (seg_lo + starts[0]) / fs, first_row,
        first_row + len(starts), spec.height, lock.z, sync_z, lock.offset_hz,
    )
    found = DeepImage(
        image=image,
        mode=spec.name,
        vis_code=spec.vis_code,
        source="sync",
        start_s=(seg_lo + starts[0]) / fs,
        first_row=first_row,
        lines=len(starts),
        offset_hz=lock.offset_hz,
        snr_db=lock.snr_db,
        sync_z=sync_z,
        audio=aud,
        text_rgb=text_rgb,
    )
    return found, (int(positions[a] - period), int(positions[b - 1] + period))


__all__ = ["MIN_SYNC_Z", "DeepImage", "deep_search"]
