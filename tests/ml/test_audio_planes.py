"""The audio planes for TextNet (``ml.audio_planes``) and their path into the reader."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from open_sstv.core.encoder import encode
from open_sstv.core.modes import MODE_TABLE, Mode
from open_sstv.core.restore import read_scans, restore_image
from open_sstv.core.sync import first_sync_offset_samples
from open_sstv.ml import textnet as tn
from open_sstv.ml.audio_planes import SUB, AudioPlanes, audio_planes

FS = 48_000
VIS_S = 0.910


def _signal(mode: Mode, noise: float = 0.0):
    spec = MODE_TABLE[mode]
    w, h = spec.width, spec.display_height
    y, x = np.mgrid[0:h, 0:w]
    pic = np.zeros((h, w, 3), np.uint8)
    pic[..., 0] = np.where((x // 8) % 2 == 0, 220, 30)  # vertical stripes, like strokes
    pic[..., 1] = np.where((y // 16) % 2 == 0, 200, 60)
    pic[..., 2] = (255 * x // w).astype(np.uint8)
    pcm = encode(Image.fromarray(pic), mode, sample_rate=FS).astype(np.float64) / 32768.0
    if noise:
        pcm = pcm + np.random.default_rng(1).normal(0, noise, pcm.size)
    first = int(round(VIS_S * FS)) + first_sync_offset_samples(spec, FS)
    period = spec.line_time_ms / 1000.0 * FS
    grid = [int(round(first + k * period)) for k in range(spec.height)]
    return spec, pcm, grid


@pytest.mark.parametrize("mode", [Mode.MARTIN_M1, Mode.SCOTTIE_S1, Mode.PD_120, Mode.ROBOT_36])
def test_planes_sit_on_the_picture_grid(mode: Mode) -> None:
    spec, pcm, grid = _signal(mode)
    reads: list = []
    img = restore_image(pcm, FS, spec, grid, 0.0, 30.0, reads=reads)
    ap = audio_planes(pcm, FS, spec, reads[0])
    rows, width = img.shape[:2]
    assert ap.hi.shape == (3, rows, width * SUB)
    assert ap.lo.shape == (6, rows, width)
    assert ap.ycc == (mode in (Mode.PD_120, Mode.ROBOT_36))
    # The fine tone, averaged back to pixels, is the scan the decoder read.
    scan = reads[0].planes[0] if not ap.ycc else None
    if scan is not None:
        back = ap.hi[0].reshape(rows, width, SUB).mean(-1)
        assert np.corrcoef(back.ravel(), (scan / 255 - 0.5).ravel())[0, 1] > 0.97


def test_spread_rises_with_noise() -> None:
    spreads = []
    for noise in (0.0, 0.3):
        spec, pcm, grid = _signal(Mode.MARTIN_M1, noise)
        got = read_scans(pcm, FS, spec, grid, 0.0, 30.0 if not noise else 0.0)
        spreads.append(float(audio_planes(pcm, FS, spec, got).lo[:3].mean()))
    assert spreads[1] > spreads[0] + 0.1


def test_bytes_round_trip_and_cuts() -> None:
    g = np.random.default_rng(0)
    ap = AudioPlanes(g.uniform(-0.7, 0.7, (3, 20, 40 * SUB)).astype(np.float32),
                     g.uniform(-0.5, 0.5, (6, 20, 40)).astype(np.float32), False)
    back = AudioPlanes.from_bytes(ap.to_bytes())
    assert np.abs(back.hi - ap.hi).max() < 1 / 127
    cut = ap.cut(2, 10, 5, 15)
    assert cut.hi.shape == (3, 8, 10 * SUB) and cut.lo.shape == (6, 8, 10)
    moved = ap.shifted(30, 4)
    assert np.array_equal(moved.lo[:, 4:24], ap.lo) and not moved.lo[:, :4].any()


def test_crops_carry_the_audio_and_fit_any_model() -> None:
    rgb = np.zeros((40, 80, 3), np.uint8)
    hi = np.full((3, 40, 80 * SUB), 0.25, np.float32)
    ap = AudioPlanes(hi, np.zeros((6, 40, 80), np.float32), True)
    crop = tn.crop_line(rgb, (10, 10, 60, 26), ap)
    assert crop.shape[0] == tn.REC_IN_AUDIO
    assert np.allclose(crop[4:7], 0.25) and crop[-2].max() == 0 and crop[-1].min() == 1
    plain = tn.crop_line(rgb, (10, 10, 60, 26))
    assert plain.shape[0] == 4
    assert np.array_equal(tn.fit_crop(crop, 4), plain)
    padded = tn.fit_crop(plain, tn.REC_IN_AUDIO)
    assert padded.shape[0] == tn.REC_IN_AUDIO and not padded[4:].any()
