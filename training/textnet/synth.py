"""Synthetic text lines degraded the way an SSTV decode degrades them.

Rendering through the full transmit, channel and decode chain costs about
a second a picture; this costs milliseconds a line, so the recognizer can
see far more glyphs. The degradations imitate what the decoded lines
show: horizontal smear (the FM demodulator's bandwidth), chroma blurred
wider than luma and shared between row pairs, rows shifted against each
other (timing jitter), a faint shifted copy (multipath), noise and
streaks, then the denoiser's softening. Real decodes stay in the mix so
the model is scored on the real thing.
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import uniform_filter1d

from open_sstv.ml import textnet as tn
from training.datagen import content
from training.datagen.text import _STYLE_FONTS, _STYLE_W, STYLES, _draw_one, font, phrase

_POOL: list[Image.Image] = []


def _background(w: int, h: int, rng: random.Random) -> Image.Image:
    """A crop of a photo (from a small per-process pool) or a procedural picture."""
    if rng.random() < 0.35:
        return content.procedural((w, h), rng)
    photos = content._photo_files()
    if not photos:
        return content.procedural((w, h), rng)
    if len(_POOL) < 64 or rng.random() < 0.02:
        im = content._load(rng.choice(photos))
        if len(_POOL) >= 64:
            _POOL[rng.randrange(len(_POOL))] = im
        else:
            _POOL.append(im)
    return content._random_crop(rng.choice(_POOL), (w, h), rng)


def _shift_rows(a: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Move each row of ``a (H, W, C)`` right by a fractional ``shifts[row]`` pixels."""
    w = a.shape[1]
    x = np.arange(w, dtype=np.float32)[None, :] - shifts[:, None]
    x = np.clip(x, 0, w - 1)
    i0 = np.floor(x).astype(np.int64)
    i1 = np.minimum(i0 + 1, w - 1)
    f = (x - i0)[..., None]
    rows = np.arange(a.shape[0])[:, None]
    return a[rows, i0] * (1 - f) + a[rows, i1] * f


def degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    a = img.astype(np.float32)
    h, w = a.shape[:2]
    g = np.random.default_rng(rng.randrange(2**31))
    # Multipath: a weaker copy a few pixels late.
    if rng.random() < 0.3:
        d = rng.uniform(0.5, 5.0)
        a = (a + rng.uniform(0.1, 0.5) * _shift_rows(a, np.full(h, d))) / 1.3
    # Timing jitter between rows.
    if rng.random() < 0.5:
        a = _shift_rows(a, g.normal(0, rng.uniform(0.2, 1.2), h).astype(np.float32))
    # YCbCr: luma smeared horizontally, chroma more, chroma shared by row pairs.
    y = a @ np.array([0.299, 0.587, 0.114], np.float32)
    cb, cr = a[..., 2] - y, a[..., 0] - y
    ky, kc = rng.choice([1, 1, 2, 3]), rng.choice([2, 3, 5, 8])

    def hblur(p: np.ndarray, k: int) -> np.ndarray:
        if k <= 1:
            return p
        return uniform_filter1d(p, k, axis=1, mode="nearest")

    y, cb, cr = hblur(y, ky), hblur(cb, kc), hblur(cr, kc)
    if rng.random() < 0.5:
        for p in (cb, cr):
            p[1::2] = p[0:h - h % 2:2][: p[1::2].shape[0]]
    # Noise, worse on chroma, and the odd streak row.
    s = rng.choice([0, 3, 6, 10, 15, 22, 30])
    y = y + g.normal(0, s, y.shape)
    cb, cr = cb + g.normal(0, 1.5 * s, cb.shape), cr + g.normal(0, 1.5 * s, cr.shape)
    if rng.random() < 0.3:
        rows = g.random(h) < rng.uniform(0.01, 0.08)
        y[rows] += g.normal(0, 60, (rows.sum(), w))
    r, b = cr + y, cb + y
    gch = (y - 0.299 * r - 0.114 * b) / 0.587
    out = np.clip(np.stack([r, gch, b], -1), 0, 255).astype(np.uint8)
    im = Image.fromarray(out)
    if rng.random() < 0.6:  # the denoiser's softening
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.3)))
    return np.asarray(im)


def synth_line(rng: random.Random) -> tuple[np.ndarray, tuple[int, int, int, int], str]:
    """One degraded line: the patch, the glyph box in it and the text."""
    while True:
        style = rng.choices(STYLES, weights=_STYLE_W)[0]
        fname = rng.choice(content_fonts(style, rng))
        text = phrase(rng)
        if style == "meme":
            text = text.upper()
        if tn.label_ok(text) and text.strip():
            break
    size = int(np.exp(rng.uniform(np.log(9), np.log(60))))
    fnt = font(fname, size)
    x0, t, r, b = fnt.getbbox(text)
    tw, th = r - x0, b - t
    m = max(4, int(0.8 * th))
    w, h = min(1400, tw + 2 * m), th + 2 * m
    img = _background(w, h, rng)
    box = _draw_one(img, text, (m, m), fnt, style, rng)
    return degrade(np.asarray(img), rng), box, text


def content_fonts(style: str, rng: random.Random) -> list[str]:
    from training.datagen.text import FONTS

    return FONTS[rng.choice(_STYLE_FONTS[style])]
