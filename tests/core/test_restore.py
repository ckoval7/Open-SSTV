# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``core.restore``: denoised decoding of a whole image."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from open_sstv.core.decoder import _PIXEL_DECODERS
from open_sstv.core.demod import baseband_frequency, demod_bandwidth_for_snr
from open_sstv.core.encoder import encode
from open_sstv.core.modes import MODE_TABLE, Mode
from open_sstv.core.restore import (
    _layout,
    _row_sigma,
    image_snr,
    restore_bandwidth,
    restore_image,
)
from open_sstv.core.sync import first_sync_offset_samples

FS = 48_000
#: PySSTV's VIS: 300 + 10 + 300 ms leader/break, then ten 30 ms bits.
VIS_S = 0.910


def _picture(mode: Mode) -> np.ndarray:
    """A test card with flat areas, edges and colour."""
    spec = MODE_TABLE[mode]
    w, h = spec.width, spec.display_height
    y, x = np.mgrid[0:h, 0:w]
    rgb = np.zeros((h, w, 3))
    rgb[..., 0] = np.where((x // 40) % 2 == 0, 220, 40)
    rgb[..., 1] = np.where((y // 32) % 2 == 0, 200, 60)
    rgb[..., 2] = 255.0 * x / w
    disc = (x - w / 2) ** 2 + (y - h / 2) ** 2 < (h / 4) ** 2
    rgb[disc] = (250, 250, 250)
    return rgb.astype(np.uint8)


def _signal(mode: Mode) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Clean audio, the exact line grid, and the source picture."""
    spec = MODE_TABLE[mode]
    pic = _picture(mode)
    pcm = encode(Image.fromarray(pic), mode, sample_rate=FS).astype(np.float64) / 32768.0
    first = int(round(VIS_S * FS)) + first_sync_offset_samples(spec, FS)
    period = spec.line_time_ms / 1000.0 * FS
    grid = [int(round(first + k * period)) for k in range(spec.height)]
    return pcm, grid, pic


def _noisy(x: np.ndarray, snr_db: float, seed: int = 1) -> np.ndarray:
    """Add white noise at ``snr_db`` in a 2500 Hz bandwidth."""
    var = float(np.mean(x**2)) / 10 ** (snr_db / 10) * (FS / 2) / 2500
    return x + np.random.default_rng(seed).normal(0.0, np.sqrt(var), x.size)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 10 * np.log10(255.0**2 / mse)


def _live(audio: np.ndarray, mode: Mode, grid: list[int], snr_db: float) -> np.ndarray:
    """The live decoder's pixel path on the same grid."""
    spec = MODE_TABLE[mode]
    inst = baseband_frequency(audio, FS, bandwidth_hz=demod_bandwidth_for_snr(snr_db, spec))
    return np.asarray(_PIXEL_DECODERS[mode](inst, FS, spec, grid))


@pytest.mark.parametrize("mode", list(Mode))
def test_every_mode_has_a_layout(mode: Mode) -> None:
    assert _layout(MODE_TABLE[mode]) is not None


@pytest.mark.parametrize(
    "mode",
    [Mode.ROBOT_36, Mode.MARTIN_M4, Mode.SCOTTIE_S4, Mode.PD_50, Mode.WRAASE_SC2_180],
)
def test_clean_signal_matches_the_live_decoder(mode: Mode) -> None:
    """Scan windows and colour conversion agree with ``core/decoder.py``."""
    audio, grid, _ = _signal(mode)
    live = _live(audio, mode, grid, 30.0)
    restored = restore_image(audio, FS, MODE_TABLE[mode], grid, 0.0, 30.0)
    assert restored is not None
    assert restored.shape == live.shape
    assert float(np.median(np.abs(restored.astype(int) - live.astype(int)))) <= 3.0


@pytest.mark.parametrize("mode", [Mode.ROBOT_36, Mode.MARTIN_M1, Mode.PD_50])
@pytest.mark.parametrize("snr_db", [15.0, 0.0])
def test_restoration_beats_the_live_decoder(mode: Mode, snr_db: float) -> None:
    audio, grid, pic = _signal(mode)
    noisy = _noisy(audio, snr_db)
    live = _psnr(_live(noisy, mode, grid, snr_db), pic)
    restored = restore_image(noisy, FS, MODE_TABLE[mode], grid, 0.0, snr_db)
    assert restored is not None
    assert _psnr(restored, pic) > live + 2.0


@pytest.mark.parametrize("snr_db", [10.0, 0.0])
def test_image_snr_is_measured_from_sync(snr_db: float) -> None:
    audio, grid, _ = _signal(Mode.SCOTTIE_S2)
    measured = image_snr(_noisy(audio, snr_db), FS, MODE_TABLE[Mode.SCOTTIE_S2], grid, 0.0)
    assert measured == pytest.approx(snr_db, abs=1.5)


def test_header_snr_is_the_fallback() -> None:
    """With too few lines to measure, the caller's SNR sets the filter."""
    audio, grid, _ = _signal(Mode.ROBOT_36)
    assert np.isnan(image_snr(audio, FS, MODE_TABLE[Mode.ROBOT_36], grid[:1], 0.0))
    assert restore_image(audio, FS, MODE_TABLE[Mode.ROBOT_36], grid[:1], 0.0, 20.0) is None


def test_bandwidth_widens_with_snr_and_shorter_pixels() -> None:
    m1, m2 = MODE_TABLE[Mode.MARTIN_M1], MODE_TABLE[Mode.MARTIN_M2]
    widths = [restore_bandwidth(s, m1) for s in (-10.0, 0.0, 10.0, 20.0, 40.0)]
    assert widths == sorted(widths)
    assert restore_bandwidth(15.0, m2) > restore_bandwidth(15.0, m1)
    # Wider than the live decoder once there is noise to remove afterwards.
    assert restore_bandwidth(15.0, m1) > demod_bandwidth_for_snr(15.0, m1)


def test_row_noise_flags_a_burst_but_not_an_edge() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(128.0, 5.0, (64, 200, 1))
    x[20:, :, 0] += 80.0  # a full-width horizontal edge
    x[40, :, 0] += rng.normal(0.0, 40.0, 200)  # one line hit by a burst
    sigma = _row_sigma(x)
    assert sigma[40] > 4 * np.median(sigma)
    assert sigma[19] == sigma[20] == np.median(sigma)


def test_burst_lines_are_rebuilt_from_their_neighbours() -> None:
    mode = Mode.MARTIN_M4
    spec = MODE_TABLE[mode]
    audio, grid, pic = _signal(mode)
    noisy = _noisy(audio, 20.0)
    rng = np.random.default_rng(5)
    hit = range(30, 128, 12)  # every 12th line from 30 on
    for k in hit:
        n = int(spec.line_time_ms / 1000.0 * FS)
        noisy[grid[k] : grid[k] + n] += rng.normal(0.0, 0.3, n)
    restored = restore_image(noisy, FS, spec, grid, 0.0, 20.0)
    assert restored is not None
    rows = list(hit)
    live = _live(noisy, mode, grid, 20.0)
    assert _psnr(restored[rows], pic[rows]) > _psnr(live[rows], pic[rows]) + 6.0


def test_cancel_returns_none() -> None:
    audio, grid, _ = _signal(Mode.ROBOT_36)
    spec = MODE_TABLE[Mode.ROBOT_36]
    assert restore_image(audio, FS, spec, grid, 0.0, 20.0, cancel=lambda: True) is None


def test_odd_line_count_keeps_every_row() -> None:
    """Robot 36 with an odd number of lines: the last Cr row has no Cb partner."""
    audio, grid, _ = _signal(Mode.ROBOT_36)
    restored = restore_image(audio, FS, MODE_TABLE[Mode.ROBOT_36], grid[:101], 0.0, 20.0)
    assert restored is not None
    assert restored.shape == (101, 320, 3)


def test_pd_lines_give_two_rows_each() -> None:
    audio, grid, _ = _signal(Mode.PD_50)
    restored = restore_image(audio, FS, MODE_TABLE[Mode.PD_50], grid[:40], 0.0, 20.0)
    assert restored is not None
    assert restored.shape == (80, MODE_TABLE[Mode.PD_50].width, 3)


def test_row_check_flags_a_burst_but_not_an_edge() -> None:
    """A row of static disagrees with both neighbours; the row on either
    side of a horizontal edge agrees with one of them."""
    from open_sstv.core.restore import _vertical_ratio  # noqa: PLC0415

    rng = np.random.default_rng(3)
    x = np.full((40, 64, 1), 60.0) + rng.normal(0, 2.0, (40, 64, 1))
    x[20:] += 120.0                      # a horizontal edge between rows 19 and 20
    x[30] += rng.normal(0, 60.0, (64, 1))  # one row of static
    r = _vertical_ratio(x)
    assert r[30] > 5.0
    assert r[19] < 2.0 and r[20] < 2.0


def test_noiseless_text_is_not_smeared() -> None:
    """With no noise, a flat background leaves the median row with nothing to
    disagree with; text rows must not then count as noisy and be rebuilt
    from their neighbours (Robot 36 lost 8 dB this way)."""
    from PIL import ImageDraw, ImageFont  # noqa: PLC0415

    from open_sstv.core.restore import _vertical_ratio  # noqa: PLC0415

    mode = Mode.ROBOT_36
    spec = MODE_TABLE[mode]
    img = Image.new("RGB", (spec.width, spec.display_height), (40, 60, 90))
    ImageDraw.Draw(img).text((20, 100), "CQ DE K3ABC", font=ImageFont.load_default(size=32),
                             fill=(255, 255, 255))
    pic = np.asarray(img)
    audio = encode(img, mode, sample_rate=FS).astype(np.float64) / 32768.0
    first = int(round(VIS_S * FS)) + first_sync_offset_samples(spec, FS)
    period = spec.line_time_ms / 1000.0 * FS
    grid = [int(round(first + k * period)) for k in range(spec.height)]
    restored = restore_image(audio, FS, spec, grid, 0.0, 30.0)
    assert restored is not None
    assert _psnr(restored, pic) >= _psnr(_live(audio, mode, grid, 30.0), pic) - 1.0

    flat = np.full((40, 64, 1), 60.0)
    flat[10:20, 8:56:4] = 250.0  # vertical strokes, no noise anywhere
    assert _vertical_ratio(flat).max() < 50.0
