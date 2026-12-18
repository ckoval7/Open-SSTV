# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``ml.runtime``: the NumPy ops the shipped models run on."""
from __future__ import annotations

import numpy as np
import pytest

from open_sstv.ml import runtime as rt


def _naive_conv1d(x, w, b, stride, padding, dilation):
    x = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    n, _, t = x.shape
    o, _, k = w.shape
    span = dilation * (k - 1) + 1
    out_t = (t - span) // stride + 1
    y = np.zeros((n, o, out_t))
    for j in range(out_t):
        seg = x[:, :, j * stride : j * stride + span : dilation]
        y[:, :, j] = np.einsum("nck,ock->no", seg, w) + b
    return y


@pytest.mark.parametrize(
    ("stride", "padding", "dilation"), [(1, 0, 1), (2, 3, 1), (1, 4, 2), (2, 2, 4)]
)
def test_conv1d_matches_the_definition(stride, padding, dilation):
    g = np.random.default_rng(0)
    x = g.standard_normal((3, 5, 40)).astype(np.float32)
    w = g.standard_normal((7, 5, 5)).astype(np.float32)
    b = g.standard_normal(7).astype(np.float32)
    got = rt.conv1d(x, w, b, stride=stride, padding=padding, dilation=dilation)
    want = _naive_conv1d(x, w, b, stride, padding, dilation)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def _naive_conv2d(x, w, b, stride, padding, dilation):
    (sh, sw), (ph, pw), (dh, dw) = stride, padding, dilation
    x = np.pad(x, ((0, 0), (ph, ph), (pw, pw)))
    o, c, kh, kw = w.shape
    ho = (x.shape[1] - dh * (kh - 1) - 1) // sh + 1
    wo = (x.shape[2] - dw * (kw - 1) - 1) // sw + 1
    y = np.zeros((o, ho, wo))
    for i in range(ho):
        for j in range(wo):
            rows = slice(i * sh, i * sh + dh * (kh - 1) + 1, dh)
            cols = slice(j * sw, j * sw + dw * (kw - 1) + 1, dw)
            patch = x[:, rows, cols]
            y[:, i, j] = np.tensordot(w, patch, axes=([1, 2, 3], [0, 1, 2])) + b
    return y


@pytest.mark.parametrize(
    ("stride", "padding", "dilation"),
    [
        ((1, 1), (1, 1), (1, 1)),
        ((2, 2), (1, 1), (1, 1)),
        ((1, 1), (2, 4), (2, 4)),
        ((2, 1), (0, 1), (1, 1)),
    ],
)
def test_conv2d_matches_the_definition(stride, padding, dilation):
    g = np.random.default_rng(1)
    x = g.standard_normal((3, 11, 14)).astype(np.float32)
    w = g.standard_normal((5, 3, 3, 3)).astype(np.float32)
    b = g.standard_normal(5).astype(np.float32)
    got = rt.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation)
    want = _naive_conv2d(x, w, b, stride, padding, dilation)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_max_pool2d_drops_a_ragged_edge():
    x = np.arange(2 * 5 * 7, dtype=np.float32).reshape(2, 5, 7)
    y = rt.max_pool2d(x, (2, 3))
    assert y.shape == (2, 2, 2)
    assert y[1, 1, 1] == x[1, 3, 5]
    assert rt.max_pool2d(x, (2, 1)).shape == (2, 2, 7)


def test_linear_and_activations():
    g = np.random.default_rng(1)
    x, w, b = g.standard_normal((4, 6)), g.standard_normal((3, 6)), g.standard_normal(3)
    np.testing.assert_allclose(rt.linear(x, w, b), x @ w.T + b, rtol=1e-5)
    z = np.array([-30.0, 0.0, 2.0])
    np.testing.assert_allclose(rt.sigmoid(z), 1 / (1 + np.exp(-z)), atol=1e-12)
    p = rt.softmax(np.array([[1000.0, 1000.0], [0.0, np.log(3.0)]]))
    np.testing.assert_allclose(p, [[0.5, 0.5], [0.25, 0.75]])


def test_save_load_round_trip_and_version_check(tmp_path):
    path = tmp_path / "m.npz"
    rt.save(path, {"a.weight": np.arange(6.0).reshape(2, 3)}, {"model": "x", "dilations": [1, 2]})
    w = rt.load(path)
    assert w["a.weight"].dtype == np.float32
    np.testing.assert_array_equal(w["a.weight"], np.arange(6.0).reshape(2, 3))
    assert w.meta["dilations"] == [1, 2]
    assert w.meta["format"] == rt.FORMAT_VERSION

    np.savez(tmp_path / "old.npz", __meta__=np.array('{"format": 0}'), x=np.zeros(1))
    with pytest.raises(ValueError, match="format 0"):
        rt.load(tmp_path / "old.npz")
