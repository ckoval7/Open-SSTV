# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``ml.linenet``: features, the NumPy forward pass and the steer hook."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from open_sstv.core.encoder import encode
from open_sstv.core.modes import MODE_TABLE, Mode
from open_sstv.core.restore import _layout, _scan_planes, demodulate, restore_image
from open_sstv.core.sync import first_sync_offset_samples
from open_sstv.ml import linenet as ln
from open_sstv.ml import runtime as rt

FS = 48_000
VIS_S = 0.910


def _signal(mode: Mode):
    spec = MODE_TABLE[mode]
    g = np.random.default_rng(3)
    pic = (g.random((spec.display_height // 8, spec.width // 8, 3)) * 255).astype(np.uint8)
    pic = np.asarray(Image.fromarray(pic).resize((spec.width, spec.display_height), Image.NEAREST))
    pcm = encode(Image.fromarray(pic), mode, sample_rate=FS).astype(np.float64) / 32768.0
    first = int(round(VIS_S * FS)) + first_sync_offset_samples(spec, FS)
    period = spec.line_time_ms / 1000.0 * FS
    return spec, pcm, [int(round(first + k * period)) for k in range(spec.height)], pic


def _random_weights(tmp_path, dt_bias_ms=None, seed: int = 0) -> rt.Weights:
    """Weights of the right shapes.

    With ``dt_bias_ms`` (one offset or a tuple of equally likely ones) every
    line predicts that distribution.
    """
    a_flat, r_flat, width = 64 * ln.WIN_T // 8, 32 * ln.ROW_W // 4, 128
    shapes = {
        "a1": (32, 4, 7), "a2": (48, 32, 5), "a3": (64, 48, 5), "a_fc": (128, a_flat),
        "r1": (24, 4, 5), "r2": (32, 24, 5), "r_fc": (64, r_flat),
        "mix": (width, 128 + 64 + ln.N_SCALARS),
        **{f"t{i}": (width, width, 5) for i in range(4)},
        "dt": (ln.DT_BINS, width), "q": (1, width),
    }
    g = np.random.default_rng(seed)
    t = {}
    for k, s in shapes.items():
        t[f"{k}.weight"] = g.standard_normal(s) * 0.05
        t[f"{k}.bias"] = np.zeros(s[0])
    if dt_bias_ms is not None:
        t["dt.weight"] *= 0.0
        hot = np.isin(np.round(ln.dt_centres_ms(), 3), np.round(np.atleast_1d(dt_bias_ms), 3))
        t["dt.bias"] = np.where(hot, 50.0, 0.0)
    path = tmp_path / "linenet.npz"
    rt.save(path, t, {"model": "linenet", "dilations": [1, 2, 4, 8]})
    return rt.load(path)


@pytest.mark.parametrize("mode", [Mode.MARTIN_M1, Mode.ROBOT_36, Mode.PD_120, Mode.SCOTTIE_S1])
def test_features_have_the_documented_shapes(mode):
    spec, pcm, grid, _ = _signal(mode)
    family, scans = _layout(spec)
    snr, inst = demodulate(pcm, FS, spec, grid, 0.0, 30.0)
    s = np.asarray(grid, np.float64)
    planes = [_scan_planes(inst, FS, s, o, span, spec.width) for o, span in scans]
    f = ln.line_features(inst, ln.envelope(pcm, FS), FS, spec, s, family, planes, snr)
    n = len(grid)
    assert f.audio.shape == (n, 4, ln.WIN_T)
    assert f.row.shape == (n, 4, ln.ROW_W)
    assert f.scalars.shape == (n, ln.N_SCALARS)
    assert all(np.isfinite(a).all() for a in (f.audio, f.row, f.scalars))
    # The sync tone sits just after the leading edge of every line, well
    # below black (1500 Hz -> 0). The restore lowpass can sit near 1200 Hz,
    # so the tone reads a little high on slow modes.
    after = int((ln.WIN_PRE_MS + 0.5 * spec.sync_pulse_ms) / 1000 * ln.FEAT_FS)
    assert np.all(f.audio[:, 0, after] < -0.5)


def test_decode_dt_takes_the_mode_not_the_mean():
    p = np.full(ln.DT_BINS, 1e-6)
    c = ln.dt_centres_ms()
    p[np.argmin(abs(c - 0.0))] = 0.45
    p[np.argmin(abs(c - 4.0))] = 0.55
    dt, conf = ln.decode_dt(np.log(p)[None])
    assert abs(dt[0] - 4.0) < 0.01
    assert 0.5 < conf[0] < 0.6


def test_forward_is_per_image_and_finite(tmp_path):
    w = _random_weights(tmp_path)
    g = np.random.default_rng(0)
    n = 21
    f = ln.LineFeatures(g.standard_normal((n, 4, ln.WIN_T)).astype(np.float32),
                        g.standard_normal((n, 4, ln.ROW_W)).astype(np.float32),
                        g.standard_normal((n, ln.N_SCALARS)).astype(np.float32))
    logits, q = ln.forward(w, f)
    assert logits.shape == (n, ln.DT_BINS) and q.shape == (n,)
    assert np.isfinite(logits).all()


def test_steer_without_weights_changes_nothing(monkeypatch):
    spec, pcm, grid, _ = _signal(Mode.ROBOT_36)
    monkeypatch.setattr(ln, "load_weights", lambda: None)
    a = restore_image(pcm, FS, spec, grid, 0.0, 30.0)
    b = restore_image(pcm, FS, spec, grid, 0.0, 30.0, steer=True)
    np.testing.assert_array_equal(a, b)


def test_steer_moves_lines_by_the_predicted_offset(tmp_path, monkeypatch):
    from open_sstv.core import restore

    # SNR is measured on the grid given, early or not; pin the bandwidth it
    # sets so that only the steer differs.
    monkeypatch.setattr(restore, "demod_bandwidth_for_snr", lambda snr, spec: 1000.0)
    spec, pcm, grid, pic = _signal(Mode.MARTIN_M1)
    plain = restore_image(pcm, FS, spec, grid, 0.0, 30.0)
    zero = _random_weights(tmp_path, 0.0)
    monkeypatch.setattr(ln, "load_weights", lambda: (zero,))
    np.testing.assert_array_equal(restore_image(pcm, FS, spec, grid, 0.0, 30.0, steer=True), plain)

    # A correction inside the deadband is label noise and is dropped.
    tiny = _random_weights(tmp_path, (0.0, ln.DT_STEP_MS))  # predicts half a bin, 0.0625 ms
    monkeypatch.setattr(ln, "load_weights", lambda: (tiny,))
    np.testing.assert_array_equal(restore_image(pcm, FS, spec, grid, 0.0, 30.0, steer=True), plain)

    # Start every line 1 ms early; a model that predicts +1 ms puts it back.
    early = [s - FS // 1000 for s in grid]
    one = _random_weights(tmp_path, 1.0)
    monkeypatch.setattr(ln, "load_weights", lambda: (one,))
    steered = restore_image(pcm, FS, spec, early, 0.0, 30.0, steer=True)
    np.testing.assert_array_equal(steered, plain)


@pytest.mark.parametrize("mode", [Mode.MARTIN_M1, Mode.SCOTTIE_S1, Mode.PD_120, Mode.ROBOT_36])
def test_shipped_weights_leave_a_clean_signal_alone(mode):
    """On a single clean path the tracker is exact; the steer must not move it."""
    ws = ln.load_weights()
    assert ws is not None and len(ws) == len(ln.WEIGHTS_FILES)
    spec, pcm, grid, _ = _signal(mode)
    a = restore_image(pcm, FS, spec, grid, 0.0, 30.0)
    b = restore_image(pcm, FS, spec, grid, 0.0, 30.0, steer=True)
    np.testing.assert_array_equal(a, b)
