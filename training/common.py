"""Shared paths and helpers for the training tools (not part of the app)."""
from __future__ import annotations

import datetime as dt
import os
import re
import wave
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("OPEN_SSTV_DATA", Path.home() / "sstv-data"))
ONAIR = DATA / "onair"
MEMES = DATA / "meme_sources"
DERIVED = DATA / "derived"

_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{6})_(.+?)_(test|upstream_main|dsp_updates|[a-z_]+?)$")
_BUILDS = ("upstream_main", "dsp_updates", "test")


def parse_name(path: str | Path) -> tuple[dt.datetime, str, str]:
    """Split ``2026-12-17_155103_scottie_s1_test`` into (time, mode, build)."""
    stem = Path(path).stem
    t = dt.datetime.strptime(stem[:17], "%Y-%m-%d_%H%M%S")
    rest = stem[18:]
    for b in _BUILDS:
        if rest.endswith("_" + b):
            return t, rest[: -len(b) - 1], b
    return t, rest, ""


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Mono float64 in [-1, 1] and the sample rate."""
    with wave.open(str(path), "rb") as w:
        fs, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"{path}: {sw}-byte samples")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, fs


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        d = d[mask]
    mse = float(d.mean())
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
