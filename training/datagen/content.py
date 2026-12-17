"""Base pictures for training: meme_sources originals, procedural art, photos.

Every generator returns an RGB ``PIL.Image`` of the requested size and a flag
saying whether the content may already contain text nobody labelled (meme
originals do), so the text model can down-weight negatives there.
"""
from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from training.common import DATA, MEMES

PHOTOS = Path(os.environ.get("OPEN_SSTV_PHOTOS", DATA / "photos"))
_EXT = (".png", ".jpg", ".jpeg", ".webp")


@lru_cache(maxsize=1)
def _meme_files() -> tuple[str, ...]:
    return tuple(sorted(str(p) for p in MEMES.glob("*/source/*") if p.suffix.lower() in _EXT))


@lru_cache(maxsize=1)
def _photo_files() -> tuple[str, ...]:
    if not PHOTOS.exists():
        return ()
    return tuple(sorted(str(p) for p in PHOTOS.rglob("*") if p.suffix.lower() in _EXT))


@lru_cache(maxsize=64)
def _load(path: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im.thumbnail((1600, 1600))
    return im


def _random_crop(im: Image.Image, size: tuple[int, int], rng: random.Random) -> Image.Image:
    """Crop at a random scale and place, then resize, as senders frame shots."""
    W, H = im.size
    ar = size[0] / size[1]
    scale = rng.uniform(0.35, 1.0)
    ch = int(min(H, W / ar) * scale)
    cw = int(ch * ar)
    x = rng.randint(0, max(0, W - cw))
    y = rng.randint(0, max(0, H - ch))
    out = im.crop((x, y, x + cw, y + ch))
    if rng.random() < 0.3:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return out.resize(size, Image.Resampling.LANCZOS)


def _fractal_noise(w: int, h: int, rng: random.Random) -> np.ndarray:
    g = np.random.default_rng(rng.randrange(2**32))
    out = np.zeros((h, w))
    amp = 1.0
    for octave in range(1, 7):
        s = 2 ** octave
        small = g.standard_normal((max(2, h * s // 64), max(2, w * s // 64)))
        out += amp * np.asarray(Image.fromarray(small.astype(np.float32)).resize((w, h), Image.Resampling.BICUBIC))
        amp *= rng.uniform(0.45, 0.65)
    out -= out.min()
    return out / (out.max() + 1e-9)


def procedural(size: tuple[int, int], rng: random.Random) -> Image.Image:
    """Shapes, bars, gradients and textures: hard vertical edges and flat fields."""
    w, h = size
    kind = rng.choice(["gradient", "noise", "bars", "checker", "flat"])
    if kind == "gradient":
        c0, c1 = np.array([rng.randint(0, 255) for _ in range(3)]), np.array([rng.randint(0, 255) for _ in range(3)])
        t = np.linspace(0, 1, w)[None, :] if rng.random() < 0.5 else np.linspace(0, 1, h)[:, None]
        arr = (1 - t[..., None]) * c0 + t[..., None] * c1
        arr = np.broadcast_to(arr, (h, w, 3))
    elif kind == "noise":
        arr = np.stack([_fractal_noise(w, h, rng) for _ in range(3)], -1) * 255
    elif kind == "bars":
        n = rng.randint(3, 12)
        cols = [[rng.randint(0, 255) for _ in range(3)] for _ in range(n)]
        idx = (np.arange(w) * n // w) if rng.random() < 0.7 else (np.arange(h) * n // h)
        arr = np.asarray(cols)[idx]
        arr = arr[None, :, :].repeat(h, 0) if arr.shape[0] == w else arr[:, None, :].repeat(w, 1)
    elif kind == "checker":
        p = rng.randint(4, 40)
        yy, xx = np.mgrid[0:h, 0:w]
        m = ((yy // p + xx // p) % 2)[..., None]
        a, b = np.array([rng.randint(0, 255) for _ in range(3)]), np.array([rng.randint(0, 255) for _ in range(3)])
        arr = m * a + (1 - m) * b
    else:
        arr = np.full((h, w, 3), [rng.randint(0, 255) for _ in range(3)])
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(rng.randint(0, 14)):
        c = tuple(rng.randint(0, 255) for _ in range(3))
        x0, y0 = rng.randint(-w // 4, w), rng.randint(-h // 4, h)
        x1, y1 = x0 + rng.randint(4, w // 2), y0 + rng.randint(4, h // 2)
        shape = rng.choice(["rect", "ellipse", "poly", "line"])
        if shape == "rect":
            d.rectangle([x0, y0, x1, y1], fill=c, outline=None if rng.random() < 0.6 else (0, 0, 0))
        elif shape == "ellipse":
            d.ellipse([x0, y0, x1, y1], fill=c)
        elif shape == "poly":
            d.polygon([(rng.randint(0, w), rng.randint(0, h)) for _ in range(rng.randint(3, 6))], fill=c)
        else:
            d.line([x0, y0, x1, y1], fill=c, width=rng.randint(1, 6))
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.0)))
    return im


def picture_in_picture(base: Image.Image, inset: Image.Image, rng: random.Random) -> Image.Image:
    """A framed thumbnail in a corner, as many SSTV templates have."""
    w, h = base.size
    tw = rng.randint(w // 6, w // 3)
    th = int(tw * rng.uniform(0.7, 1.0))
    t = inset.resize((tw, th))
    x = rng.choice([4, w - tw - 4])
    y = rng.choice([4, h - th - 4])
    d = ImageDraw.Draw(base)
    d.rectangle([x - 3, y - 3, x + tw + 2, y + th + 2], fill=rng.choice([(255, 255, 255), (200, 200, 200), (0, 0, 0)]))
    base.paste(t, (x, y))
    return base


def base_image(size: tuple[int, int], rng: random.Random) -> tuple[Image.Image, bool]:
    """A base picture and whether it may hold unlabelled text."""
    memes, photos = _meme_files(), _photo_files()
    r = rng.random()
    if photos and r < 0.5:
        path = rng.choice(photos)
        im, has_text = _random_crop(_load(path), size, rng), "/local/text/" in path
    elif memes and r < 0.75:
        im, has_text = _random_crop(_load(rng.choice(memes)), size, rng), True
    else:
        im, has_text = procedural(size, rng), False
    if rng.random() < 0.2:
        src = photos or memes
        inset = _random_crop(_load(rng.choice(src)), (160, 128), rng) if src else procedural((160, 128), rng)
        im = picture_in_picture(im, inset, rng)
        has_text = True  # the inset may be a screenshot or a meme
    return im, has_text
