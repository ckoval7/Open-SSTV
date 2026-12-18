# SPDX-License-Identifier: GPL-3.0-or-later
"""LineNet: per-line timing steer for ``restore_image``.

On a two-path HF channel the line tracker locks to the first-arriving
path, while FM capture makes the picture follow whichever path is
stronger at that moment. LineNet looks at the audio around each tracked
sync pulse and at the decoded row, and predicts how far the line's
picture actually sits from the tracked start. It steers timing only:
pixels still come from the audio.

The features are built here so training (``training/linenet``) and the
app compute exactly the same inputs:

- audio, ``(L, 4, T)``: instantaneous frequency and log envelope in two
  windows per line, one at the sync's leading edge and one at its
  trailing edge, at 12 kHz;
- row, ``(L, 4, W)``: the line's decoded scans plus luma, unclipped;
- scalars, ``(L, 6)``: colour family, sync length, pixel length and SNR.

The network encodes each line, mixes neighbouring lines with dilated
convolutions (the dominant path changes slowly), and outputs a
distribution over timing offsets plus a line quality estimate.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from open_sstv.ml import runtime as rt

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from open_sstv.core.modes import ModeSpec

FEAT_FS = 12_000.0
WIN_PRE_MS = 6.0
WIN_T = 256
ROW_W = 128
DT_MIN_MS = -3.0
DT_STEP_MS = 0.125
DT_BINS = 97  # -3 .. +9 ms
N_SCALARS = 6
#: Corrections smaller than this are dropped. The training labels are only
#: good to about a 16 kHz sample (0.06 ms), and on a clean signal the
#: tracker is already exact, so a smaller shift is label noise.
DEADBAND_MS = 0.1
#: Weight files averaged at inference (an ensemble of independently trained
#: models; missing files are skipped).
WEIGHTS_FILES: tuple[str, ...] = ("linenet.npz", "linenet_sync.npz")


@dataclass(frozen=True)
class LineFeatures:
    audio: NDArray[np.float32]  # (L, 4, WIN_T)
    row: NDArray[np.float32]  # (L, 4, ROW_W)
    scalars: NDArray[np.float32]  # (L, N_SCALARS)


@dataclass(frozen=True)
class LineSteer:
    dt_ms: NDArray[np.float64]  # timing correction per line, ms
    confidence: NDArray[np.float64]  # probability mass near the chosen offset
    quality: NDArray[np.float64]  # predicted log(1 + luma RMSE) per line


def dt_centres_ms() -> NDArray[np.float64]:
    return DT_MIN_MS + DT_STEP_MS * np.arange(DT_BINS)


def _moving_mean(x: NDArray, n: int) -> NDArray:
    if n <= 1:
        return np.asarray(x, np.float64)
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    out = (c[n:] - c[:-n]) / n
    pad = n - 1
    return np.pad(out, (pad // 2, pad - pad // 2), mode="edge")


def envelope(audio: NDArray, fs: float) -> NDArray[np.float64]:
    """RMS envelope of ``audio`` over about 0.33 ms."""
    a = np.asarray(audio, np.float64)
    return np.sqrt(_moving_mean(a * a, max(1, int(round(fs / 3000.0)))))


def _windows(track: NDArray, fs: float, at: NDArray) -> NDArray:
    """Sample ``track`` (pre-smoothed) at 12 kHz from ``at - WIN_PRE_MS``."""
    t = (np.arange(WIN_T) / FEAT_FS - WIN_PRE_MS / 1000.0) * fs
    pos = at[:, None] + t[None, :]
    return np.interp(pos, np.arange(track.size), track)


def _resample_row(plane: NDArray, width: int) -> NDArray:
    """Area-average each row of ``plane`` to ``width`` columns."""
    w = plane.shape[1]
    edges = np.linspace(0.0, w, width + 1)
    c = np.concatenate([np.zeros((plane.shape[0], 1)), np.cumsum(plane, axis=1)], axis=1)
    lo = np.array([np.interp(edges[:-1], np.arange(w + 1), r) for r in c])
    hi = np.array([np.interp(edges[1:], np.arange(w + 1), r) for r in c])
    return (hi - lo) / np.diff(edges)


def row_channels(family: str, planes: list[NDArray]) -> NDArray:
    """Stack one image's scan planes into four channels per line."""
    if family == "rgb":
        r, g, b = planes
        return np.stack([r, g, b, 0.299 * r + 0.587 * g + 0.114 * b], axis=1)
    if family == "pd":
        return np.stack(planes, axis=1)  # Y0, Cr, Cb, Y1
    y, c = planes
    return np.stack([y, c, np.full_like(y, 128.0), y], axis=1)


def line_features(
    inst: NDArray,
    env: NDArray,
    fs: float,
    spec: ModeSpec,
    starts: NDArray,
    family: str,
    planes: list[NDArray],
    snr_db: float,
) -> LineFeatures:
    """Build LineNet inputs for the lines at ``starts`` (samples).

    ``inst`` is ``baseband_frequency`` output and ``env`` is ``envelope``
    of the same audio; ``planes`` are ``restore._scan_planes`` read at
    ``starts``.
    """
    from open_sstv.core.demod import _luma_pixel_ms

    s = np.asarray(starts, np.float64)
    smooth = max(1, int(round(fs / FEAT_FS)))
    f = np.clip((_moving_mean(inst, smooth) - 1500.0) / 400.0, -4.0, 4.0)
    logenv = np.log(_moving_mean(env, smooth) + 1e-9)
    sync = spec.sync_pulse_ms / 1000.0 * fs
    chans = []
    for at in (s, s + sync):
        e = _windows(logenv, fs, at)
        chans += [_windows(f, fs, at), e]
    audio = np.stack(chans, axis=1)
    ref = np.median(audio[:, [1, 3]])
    audio[:, 1] -= ref
    audio[:, 3] -= ref
    rows = row_channels(family, planes)
    rows = np.stack([_resample_row(rows[:, k], ROW_W) for k in range(4)], axis=1)
    rows = np.clip((rows - 128.0) / 128.0, -2.0, 2.0)
    fam = {"rgb": 0, "pd": 1, "robot": 2}[family]
    sc = np.zeros((s.size, N_SCALARS))
    sc[:, fam] = 1.0
    sc[:, 3] = spec.sync_pulse_ms / 20.0
    sc[:, 4] = _luma_pixel_ms(spec) / 0.5
    sc[:, 5] = np.clip(snr_db, -10.0, 40.0) / 20.0
    return LineFeatures(audio.astype(np.float32), rows.astype(np.float32), sc.astype(np.float32))


def forward(w: rt.Weights, feats: LineFeatures) -> tuple[NDArray, NDArray]:
    """Return ``(dt_logits (L, DT_BINS), quality (L,))`` for one image."""
    a = feats.audio
    a = rt.relu(rt.conv1d(a, w["a1.weight"], w["a1.bias"], stride=2, padding=3))
    a = rt.relu(rt.conv1d(a, w["a2.weight"], w["a2.bias"], stride=2, padding=2))
    a = rt.relu(rt.conv1d(a, w["a3.weight"], w["a3.bias"], stride=2, padding=2))
    a = rt.relu(rt.linear(a.reshape(a.shape[0], -1), w["a_fc.weight"], w["a_fc.bias"]))
    r = feats.row
    r = rt.relu(rt.conv1d(r, w["r1.weight"], w["r1.bias"], stride=2, padding=2))
    r = rt.relu(rt.conv1d(r, w["r2.weight"], w["r2.bias"], stride=2, padding=2))
    r = rt.relu(rt.linear(r.reshape(r.shape[0], -1), w["r_fc.weight"], w["r_fc.bias"]))
    h = np.concatenate([a, r, feats.scalars], axis=1)
    h = rt.relu(rt.linear(h, w["mix.weight"], w["mix.bias"]))
    seq = h.T[None]  # (1, C, L)
    for i, d in enumerate(w.meta["dilations"]):
        k = f"t{i}"
        t = rt.conv1d(seq, w[f"{k}.weight"], w[f"{k}.bias"], padding=2 * d, dilation=d)
        seq = seq + rt.relu(t)
    h = seq[0].T
    logits = rt.linear(h, w["dt.weight"], w["dt.bias"])
    quality = rt.linear(h, w["q.weight"], w["q.bias"])[:, 0]
    return logits, quality


def decode_dt(logits: NDArray) -> tuple[NDArray, NDArray]:
    """Pick the most likely offset per line, refined over its ±2 bins.

    Taking the mode rather than the mean keeps the choice on one path when
    two paths are both plausible; a mean would land between them.
    """
    p = rt.softmax(logits.astype(np.float64), axis=-1)
    k = np.argmax(p, axis=-1)
    idx = np.clip(k[:, None] + np.arange(-2, 3), 0, DT_BINS - 1)
    pk = np.take_along_axis(p, idx, axis=-1)
    centre = dt_centres_ms()[idx]
    dt = (pk * centre).sum(-1) / pk.sum(-1)
    return dt, pk.sum(-1)


@lru_cache(maxsize=4)
def _load(files: tuple[str, ...]) -> tuple[rt.Weights, ...] | None:
    ws = tuple(rt.load(rt.WEIGHTS_DIR / f) for f in files if (rt.WEIGHTS_DIR / f).exists())
    return ws or None


def load_weights() -> tuple[rt.Weights, ...] | None:
    """The shipped LineNet weights (``WEIGHTS_FILES``), or ``None`` if none ship."""
    return _load(WEIGHTS_FILES)


def steer(
    feats: LineFeatures, weights: rt.Weights | tuple[rt.Weights, ...] | None = None
) -> LineSteer | None:
    """Run LineNet on one image's features; ``None`` if no weights ship.

    With several weight sets, their offset distributions are averaged
    before the offset is chosen.
    """
    ws = weights if weights is not None else load_weights()
    if ws is None:
        return None
    if isinstance(ws, rt.Weights):
        ws = (ws,)
    outs = [forward(w, feats) for w in ws]
    p = np.mean([rt.softmax(lo.astype(np.float64), axis=-1) for lo, _ in outs], axis=0)
    logits = np.log(p + 1e-12)
    q = np.mean([qq for _, qq in outs], axis=0)
    dt, conf = decode_dt(logits)
    dt = np.where(np.abs(dt) < DEADBAND_MS, 0.0, dt)
    return LineSteer(dt, conf, q.astype(np.float64))


__all__ = [
    "DT_BINS", "LineFeatures", "LineSteer", "decode_dt", "dt_centres_ms", "envelope",
    "forward", "line_features", "load_weights", "steer",
]
