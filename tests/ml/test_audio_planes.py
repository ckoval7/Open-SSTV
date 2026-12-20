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



def test_the_detector_sees_every_sub_column_on_the_picture_grid() -> None:
    hi = np.zeros((3, 6, 5 * SUB), np.float32)
    hi[1, 2, 3 * SUB + 2] = 1.0  # green, row 2, column 3, third sub-window
    lo = np.zeros((6, 6, 5), np.float32)
    lo[4, 1, 0] = 0.5
    ap = AudioPlanes(hi, lo, False)
    d = ap.dense(8, 4)  # two rows of padding, one column cut
    assert d.shape == (3 * SUB + 6, 8, 4)
    assert d[1 * SUB + 2, 2, 3] == 1.0 and d.sum() == 1.5
    assert d[3 * SUB + 4, 1, 0] == 0.5
    x = tn.det_input(np.zeros((8, 4, 3), np.uint8), ap)
    assert x.shape[0] == tn.DET_IN_AUDIO and x[-2].min() == 1 and x[-1].max() == 0
    half = ap.half()
    assert half.hi.shape == (3, 3, 2 * SUB) and half.lo.shape == (6, 3, 2)
    # sub-columns 14 (pixel 3) -> half pixel 1, sub-window 3; a quarter of the 2 x 2 mean
    assert half.hi[1, 1, SUB + 3] == 0.25


def test_an_audio_detector_matches_torch_and_runs_without_audio(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    from training.textnet.model import Detector, export, parity

    torch.manual_seed(0)
    m = Detector(width=16, n_in=tn.DET_IN_AUDIO).eval()
    export(m, tmp_path / "d.npz")
    assert parity(m, tmp_path / "d.npz") < 1e-4
    from open_sstv.ml import runtime as rt
    w = rt.load(tmp_path / "d.npz")
    rgb = np.zeros((32, 48, 3), np.uint8)
    assert tn.detect_map(w, rgb).shape == (8, 12)
    assert tn.detect_boxes(w, np.zeros((64, 64, 3), np.uint8),
                           AudioPlanes(np.zeros((3, 64, 64 * SUB), np.float32),
                                       np.zeros((6, 64, 64), np.float32), True)) is not None


def test_best_shift_finds_how_two_decodes_sit() -> None:
    from open_sstv.ml.audio_planes import best_shift

    g = np.random.default_rng(2)
    a = np.kron(g.uniform(0, 255, (40, 40)), np.ones((4, 4)))  # blocks, like a picture
    b = np.zeros_like(a)
    b[3:, :-2] = a[:-3, 2:]  # a decoder that started 3 rows later, 2 columns left
    assert best_shift(a, b) == (3, -2)
    assert best_shift(a, g.uniform(0, 255, a.shape)) is None
    assert best_shift(a, a[:, :100]) is None


def test_live_pictures_are_read_from_a_restored_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    from open_sstv.core.decoder import decode_wav
    from open_sstv.ml import text_reading as trd
    from open_sstv.ml.textnet import TextRead

    spec, pcm, _ = _signal(Mode.MARTIN_M1)
    lead = np.zeros(FS // 2)
    x = np.concatenate([lead, pcm, lead])
    picture = decode_wav(x, FS).image
    seen: list = []

    def fake_read(rgb, w, known_calls=(), audio=None):
        seen.append((rgb, audio))
        return [TextRead("K3ABC", (0, 0, 40, 16), 0.95, -1.0, 1.0, 0.9)]
    monkeypatch.setattr(trd, "read_text", fake_read)
    monkeypatch.setattr("open_sstv.ml.textnet.load_weights", lambda: object())
    picture.info[trd.RECORDING_INFO_KEY] = (x, FS, Mode.MARTIN_M1)
    got = trd.read_picture_text(picture)
    copy = picture.info[trd.RESTORED_INFO_KEY]
    assert trd.RECORDING_INFO_KEY not in picture.info
    assert seen[0][0] is copy.rgb and seen[0][1] is copy.audio
    assert isinstance(copy.audio, AudioPlanes) and copy.audio.hi.shape[1] == copy.rgb.shape[0]
    assert abs(copy.dy) <= 2 and abs(copy.dx) <= 2
    x0, y0 = got.reads[0].box[:2]
    assert (x0, y0) == (max(copy.dx, 0), max(copy.dy, 0))  # moved onto the live picture
    trd.read_picture_text(picture)  # a second read reuses the copy
    assert seen[1][0] is copy.rgb


def test_a_recording_without_the_picture_falls_back_to_the_picture(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from open_sstv.ml import text_reading as trd

    seen: list = []
    monkeypatch.setattr(trd, "read_text", lambda rgb, w, known_calls=(), audio=None:
                        seen.append((rgb.shape, audio)) or [])
    monkeypatch.setattr("open_sstv.ml.textnet.load_weights", lambda: object())
    picture = Image.new("RGB", (320, 256))
    picture.info[trd.RECORDING_INFO_KEY] = (np.zeros(FS * 2), FS, Mode.MARTIN_M1)  # no VIS
    trd.read_picture_text(picture)
    assert picture.info[trd.RESTORED_INFO_KEY] is None
    assert seen == [((256, 320, 3), None)]
