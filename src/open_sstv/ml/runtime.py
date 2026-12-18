# SPDX-License-Identifier: GPL-3.0-or-later
"""NumPy inference for the small decode-assist models.

The models are trained in PyTorch (``training/``) and shipped as ``.npz``
weight files, so the app needs nothing beyond NumPy to run them. Each file
holds the float32 tensors by name plus a ``__meta__`` JSON string with the
model name, format version and hyperparameters. Batch norm is folded into
the preceding layer at export, so every op here is a plain convolution,
matrix product or elementwise function.

Layouts follow PyTorch: ``conv1d`` takes ``(N, C, T)`` and weights
``(out, in, k)``; ``conv2d`` takes ``(C, H, W)`` (one image) and weights
``(out, in, kh, kw)``; ``linear`` takes ``(..., in)`` and weights
``(out, in)``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

if TYPE_CHECKING:
    from numpy.typing import NDArray

FORMAT_VERSION = 1
WEIGHTS_DIR = Path(__file__).with_name("weights")


@dataclass(frozen=True)
class Weights:
    """Named float32 tensors and the metadata saved with them."""

    tensors: dict[str, NDArray[np.float32]]
    meta: dict

    def __getitem__(self, name: str) -> NDArray[np.float32]:
        return self.tensors[name]


def load(path: str | Path) -> Weights:
    """Read a weight file written by ``save``.

    Raise ``ValueError`` when the file's format version is not this
    runtime's, so a stale file is never run with the wrong layout.
    """
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        tensors = {
            k: np.ascontiguousarray(z[k], dtype=np.float32) for k in z.files if k != "__meta__"
        }
    if meta.get("format") != FORMAT_VERSION:
        raise ValueError(
            f"{path}: weight format {meta.get('format')}, runtime expects {FORMAT_VERSION}"
        )
    return Weights(tensors, meta)


def save(path: str | Path, tensors: dict[str, NDArray], meta: dict) -> None:
    """Write ``tensors`` as float32 with ``meta`` (the format version is added)."""
    meta = {**meta, "format": FORMAT_VERSION}
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()}
    np.savez(Path(path), __meta__=np.array(json.dumps(meta)), **arrays)


def conv1d(
    x: NDArray,
    w: NDArray,
    b: NDArray | None = None,
    *,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> NDArray[np.float32]:
    """1-D convolution (cross-correlation, as in PyTorch) of ``(N, C, T)``."""
    if padding:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    k = w.shape[-1]
    span = dilation * (k - 1) + 1
    cols = sliding_window_view(x, span, axis=-1)[:, :, ::stride, ::dilation]  # N C T' K
    y = np.einsum("nctk,ock->not", cols, w, optimize=True)
    if b is not None:
        y += b[None, :, None]
    return y.astype(np.float32, copy=False)


def _pair(v: int | tuple[int, int]) -> tuple[int, int]:
    return (v, v) if isinstance(v, int) else (int(v[0]), int(v[1]))


def conv2d(
    x: NDArray,
    w: NDArray,
    b: NDArray | None = None,
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
) -> NDArray[np.float32]:
    """2-D convolution (cross-correlation, as in PyTorch) of one ``(C, H, W)`` image."""
    (sh, sw), (ph, pw), (dh, dw) = _pair(stride), _pair(padding), _pair(dilation)
    if ph or pw:
        x = np.pad(x, ((0, 0), (ph, ph), (pw, pw)))
    kh, kw = w.shape[-2:]
    cols = sliding_window_view(x, (dh * (kh - 1) + 1, dw * (kw - 1) + 1), axis=(1, 2))
    cols = cols[:, ::sh, ::sw, ::dh, ::dw]  # C H' W' kh kw
    y = np.tensordot(w, cols, axes=([1, 2, 3], [0, 3, 4]))  # O H' W'
    if b is not None:
        y += b[:, None, None]
    return y.astype(np.float32, copy=False)


def max_pool2d(x: NDArray, kernel: int | tuple[int, int]) -> NDArray:
    """Non-overlapping max pooling of ``(C, H, W)``; a ragged edge is dropped, as in PyTorch."""
    kh, kw = _pair(kernel)
    c, h, w = x.shape
    h, w = h // kh, w // kw
    return x[:, : h * kh, : w * kw].reshape(c, h, kh, w, kw).max(axis=(2, 4))


def linear(x: NDArray, w: NDArray, b: NDArray | None = None) -> NDArray[np.float32]:
    """``x @ w.T + b`` over the last axis."""
    y = x @ w.T
    if b is not None:
        y = y + b
    return y.astype(np.float32, copy=False)


def relu(x: NDArray) -> NDArray:
    return np.maximum(x, 0.0)


def sigmoid(x: NDArray) -> NDArray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def softmax(x: NDArray, axis: int = -1) -> NDArray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


__all__ = [
    "FORMAT_VERSION", "WEIGHTS_DIR", "Weights", "conv1d", "conv2d", "linear", "load",
    "max_pool2d", "relu", "save", "sigmoid", "softmax",
]
