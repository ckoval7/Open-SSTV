# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``core.deep_search``: every image in a recording, after reception."""
from __future__ import annotations

import threading
import tracemalloc

import numpy as np
import pytest
from PIL import Image
from scipy.signal import hilbert, resample

from open_sstv.core import deep_search as ds
from open_sstv.core.deep_search import _extent, _filtered, deep_search
from open_sstv.core.dsp_utils import sstv_bandpass
from open_sstv.core.encoder import encode
from open_sstv.core.modes import MODE_TABLE, Mode
from open_sstv.core.sync_detect import SyncLock

FS = 48_000
#: PySSTV's VIS: 300 + 10 + 300 ms leader/break, then ten 30 ms bits.
VIS_S = 0.910


def _picture(mode: Mode) -> Image.Image:
    spec = MODE_TABLE[mode]
    w, h = spec.width, spec.display_height
    y, x = np.mgrid[0:h, 0:w]
    rgb = np.stack(((x * 255 // w), (y * 255 // h), ((x + y) * 3 % 256)), axis=-1)
    return Image.fromarray(rgb.astype(np.uint8))


def _audio(mode: Mode) -> tuple[np.ndarray, int]:
    """Clean audio for ``mode`` and the sample where its VIS header ends."""
    pcm = encode(_picture(mode), mode, sample_rate=FS).astype(np.float64) / 32768.0
    return pcm, int(round(VIS_S * FS))


def _noisy(x: np.ndarray, snr_db: float, *, offset_hz: float = 0.0,
           ppm: float = 0.0, seed: int = 1) -> np.ndarray:
    """Add white noise at ``snr_db`` in 2500 Hz, mistuning and clock drift."""
    if ppm:
        x = resample(x, int(round(x.size * (1.0 + ppm * 1e-6))))
    if offset_hz:
        n = np.arange(x.size)
        x = np.real(hilbert(x) * np.exp(2j * np.pi * offset_hz * n / FS))
    power = float(np.mean(x[np.abs(x) > 0] ** 2))
    var = power / 10 ** (snr_db / 10) * (FS / 2) / 2500
    return x + np.random.default_rng(seed).normal(0.0, np.sqrt(var), x.size)


def _gap(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * FS))


def test_complete_image_from_its_header() -> None:
    pcm, _ = _audio(Mode.ROBOT_36)
    found = deep_search(_noisy(np.concatenate((_gap(2), pcm, _gap(2))), 10.0), FS)
    assert len(found) == 1
    img = found[0]
    assert (img.mode, img.source, img.vis_code) == (Mode.ROBOT_36, "vis", 0x08)
    assert img.complete
    assert img.image.size == (320, 240)


def test_image_without_header_at_low_snr() -> None:
    """With the header gone, line sync alone finds the mode and every line."""
    pcm, vis_end = _audio(Mode.ROBOT_36)
    x = np.concatenate((_gap(4), pcm[vis_end:], _gap(4)))
    found = deep_search(_noisy(x, -6.0, offset_hz=50.0, ppm=120.0), FS)
    assert len(found) == 1
    img = found[0]
    assert (img.mode, img.source, img.first_row) == (Mode.ROBOT_36, "sync", 0)
    assert img.lines >= 236
    assert abs(img.offset_hz - 50.0) < 10.0
    assert abs(img.start_s - 4.0) < 0.05


def test_partial_image_without_a_header_starts_at_the_top() -> None:
    """Sync cannot place lines in the image, so they go at the top, as live."""
    pcm, vis_end = _audio(Mode.ROBOT_36)
    spec = MODE_TABLE[Mode.ROBOT_36]
    line = spec.line_time_ms / 1000.0 * FS
    cut = int(vis_end + 100 * line + line / 3)
    found = deep_search(_noisy(np.concatenate((pcm[cut:], _gap(3))), 0.0), FS)
    assert len(found) == 1
    img = found[0]
    # Lines 101–239 survive; line 100's sync was cut.
    assert img.first_row == 0
    assert img.lines in range(spec.height - 102, spec.height - 99)
    pixels = np.asarray(img.image)
    assert pixels[2 : img.lines].mean() > 40
    assert not pixels[img.lines :].any()


def test_line_count_chooses_between_modes_with_the_same_timing() -> None:
    """Martin M3 sends Martin M1's lines, half as many."""
    pcm, vis_end = _audio(Mode.MARTIN_M3)
    x = np.concatenate((_gap(3), pcm[vis_end:], _gap(3)))
    found = deep_search(_noisy(x, 0.0), FS)
    assert [(f.mode, f.complete) for f in found] == [(Mode.MARTIN_M3, True)]


def test_every_image_in_a_recording() -> None:
    """A header-less image after a complete one is found in the gap."""
    first, _ = _audio(Mode.ROBOT_36)
    second, vis_end = _audio(Mode.PD_50)
    x = np.concatenate((_gap(2), first, _gap(1), second[vis_end:], _gap(2)))
    found = deep_search(_noisy(x, 0.0), FS)
    assert [(f.mode, f.source, f.complete) for f in found] == [
        (Mode.ROBOT_36, "vis", True),
        (Mode.PD_50, "sync", True),
    ]
    assert found[0].start_s < found[1].start_s


def test_header_before_a_stronger_one_is_found() -> None:
    """A mistuned header used to be skipped if one on frequency came later."""
    first, _ = _audio(Mode.ROBOT_36)
    first = _noisy(np.concatenate((_gap(2), first)), 10.0, offset_hz=100.0)
    second, _ = _audio(Mode.ROBOT_36)
    second = _noisy(np.concatenate((_gap(2), second, _gap(2))), 10.0, seed=2)
    found = deep_search(np.concatenate((first, second)), FS)
    assert [(f.source, f.complete) for f in found] == [("vis", True)] * 2


def test_search_goes_on_after_a_lock_that_is_no_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """A false lock early in a long recording must not end the search."""
    real = ds.detect_line_sync
    calls: list[int] = []

    def fake(x: np.ndarray, fs: int, **kw: bool) -> SyncLock | None:
        calls.append(x.size)
        if len(calls) == 1:
            return SyncLock(Mode.MARTIN_M1, 0.0, 0.446446 * fs, 0.0, 100, 9.5, 0.0)
        return real(x, fs, **kw)

    monkeypatch.setattr(ds, "detect_line_sync", fake)
    monkeypatch.setattr(ds, "_WINDOW_S", 40.0)
    pcm, vis_end = _audio(Mode.ROBOT_36)
    x = _noisy(np.concatenate((_gap(45), pcm[vis_end:], _gap(2))), 6.0)
    found = deep_search(x, FS, station_ids=False)
    assert [(f.mode, f.source) for f in found] == [(Mode.ROBOT_36, "sync")]


def test_filtering_in_pieces_matches_the_whole() -> None:
    x = np.random.default_rng(3).normal(size=8 * FS)
    whole = sstv_bandpass(x, FS)
    for lo, hi in ((0, 3 * FS), (3 * FS, 5 * FS), (5 * FS, 8 * FS)):
        np.testing.assert_allclose(_filtered(x, FS, lo, hi), whole[lo:hi], atol=1e-6)


def test_memory_does_not_grow_with_the_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole file used to be filtered at once, about 200 MB a minute."""
    monkeypatch.setattr(ds, "_WINDOW_S", 60.0)
    rng = np.random.default_rng(4)

    def peak(minutes: int) -> int:
        x = rng.normal(0.0, 0.02, minutes * 60 * FS).astype(np.float32)
        tracemalloc.start()
        try:
            deep_search(x, FS)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    assert peak(3) < 1.1 * peak(1)


def test_restart_ends_the_image_before_it() -> None:
    """A station that restarts sends the same mode's header again."""
    pcm, _ = _audio(Mode.ROBOT_36)
    spec = MODE_TABLE[Mode.ROBOT_36]
    partial = pcm[: int(VIS_S * FS + 40 * spec.line_time_ms / 1000.0 * FS)]
    x = np.concatenate((_gap(2), partial, _gap(0.5), pcm, _gap(2)))
    found = deep_search(_noisy(x, 10.0), FS)
    assert [(f.mode, f.source) for f in found] == [(Mode.ROBOT_36, "vis")] * 2
    assert 36 <= found[0].lines <= 42
    assert found[1].complete


def test_header_without_sync_is_not_an_image() -> None:
    """A header followed by noise is a false start, not a black image."""
    pcm, vis_end = _audio(Mode.MARTIN_M2)
    x = np.concatenate((_gap(2), pcm[:vis_end], _gap(40)))
    assert deep_search(_noisy(x, 10.0), FS) == []


def test_noise_is_not_an_image() -> None:
    rng = np.random.default_rng(5)
    assert deep_search(rng.normal(size=90 * FS), FS) == []


def test_cancel_returns_promptly() -> None:
    pcm, vis_end = _audio(Mode.ROBOT_36)
    cancel = threading.Event()
    cancel.set()
    assert deep_search(_noisy(pcm[vis_end:], 0.0), FS, cancel=cancel) == []


@pytest.mark.parametrize("samples", [np.zeros(0), np.zeros((2, 100)), np.zeros(FS)])
def test_degenerate_input(samples: np.ndarray) -> None:
    assert deep_search(samples, FS) == []


def test_extent_finds_the_run_with_sync() -> None:
    rng = np.random.default_rng(2)
    evidence = rng.normal(0.0, 0.2, 300)
    evidence[80:250] += 0.3
    a, b, z = _extent(evidence, anchored=False)
    assert abs(a - 80) <= 3
    assert abs(b - 250) <= 3
    assert z > 9
    a, b, _ = _extent(evidence[80:], anchored=True)
    assert a == 0
    assert abs(b - 170) <= 3


def test_extent_of_noise_is_not_significant() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        ext = _extent(rng.normal(0.0, 0.2, 300), anchored=False)
        assert ext is None or ext[2] < 6


def test_the_text_readers_copy_is_closer_to_the_picture() -> None:
    """The picture keeps its grain; only the copy TextNet reads is smoothed."""
    pcm, _ = _audio(Mode.MARTIN_M2)
    audio = _noisy(np.concatenate((_gap(2), pcm, _gap(2))), 3.0)
    clean = np.asarray(_picture(Mode.MARTIN_M2), dtype=float)

    def error(rgb: object) -> float:
        return float(np.mean(np.abs(np.asarray(rgb, dtype=float) - clean)))

    (img,) = deep_search(audio, FS, audio_planes=True)
    assert img.complete
    assert error(img.text_rgb) < 0.7 * error(img.image)


def test_images_are_drawn_like_live_reception() -> None:
    from open_sstv.core.decoder import decode_wav  # noqa: PLC0415

    pcm, _ = _audio(Mode.MARTIN_M2)
    audio = _noisy(np.concatenate((_gap(2), pcm, _gap(2))), 10.0)
    (img,) = deep_search(audio, FS)
    live = decode_wav(audio, FS)
    assert live is not None
    a, b = (np.asarray(i, dtype=float) for i in (img.image, live.image))
    clean = np.asarray(_picture(Mode.MARTIN_M2), dtype=float)
    # The same noise in the same pixels, not just a similar picture.
    assert np.abs(a - b).mean() < 0.2 * np.abs(b - clean).mean()


def test_station_ids_after_an_image() -> None:
    from open_sstv.core.cw import make_cw  # noqa: PLC0415
    from open_sstv.core.fskid import make_fskid  # noqa: PLC0415

    pcm, _ = _audio(Mode.ROBOT_36)
    cw = make_cw("DE K3ABC", wpm=25, tone_hz=900, sample_rate=FS).astype(np.float64) / 32767 * 0.5
    x = np.concatenate((_gap(2), pcm, _gap(0.4), make_fskid("K3ABC", FS), _gap(0.5), cw, _gap(3)))
    (img,) = deep_search(_noisy(x, 10.0), FS)
    assert img.end_s == pytest.approx(2 + pcm.size / FS, abs=0.1)
    assert [(s.kind, s.call) for s in img.station_ids] == [("fsk", "K3ABC"), ("cw", "K3ABC")]
    assert deep_search(_noisy(x, 10.0), FS, station_ids=False)[0].station_ids == ()


def test_audio_planes_come_with_the_text_readers_copy() -> None:
    """Asking for them leaves the picture itself unchanged."""
    pcm, _ = _audio(Mode.MARTIN_M2)
    audio = _noisy(np.concatenate((_gap(2), pcm, _gap(2))), 6.0)
    (plain,) = deep_search(audio, FS)
    (full,) = deep_search(audio, FS, audio_planes=True)
    assert np.array_equal(np.asarray(full.image), np.asarray(plain.image))
    assert full.audio is not None and full.text_rgb is not None
    assert plain.audio is None and plain.text_rgb is None


def test_steering_moves_the_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    from open_sstv.core import restore  # noqa: PLC0415

    pcm, _ = _audio(Mode.MARTIN_M2)
    audio = np.concatenate((_gap(2), pcm, _gap(2)))
    pixel = MODE_TABLE[Mode.MARTIN_M2].line_time_ms / 1000.0 * FS / 990.0
    monkeypatch.setattr(restore, "_steer_starts",
                        lambda audio, fs, spec, starts, *rest: starts + 40 * pixel)
    (plain,) = deep_search(audio, FS)
    (moved,) = deep_search(audio, FS, steer=True)
    assert np.abs(np.asarray(moved.image, float) - np.asarray(plain.image, float)).mean() > 2.0
