"""Varied lettering for training pictures (``make_data --profile varied``).

``text.render_text`` draws straight lines in eight styles from 49 fonts. On
the air there is far more: warped word art, hollow and glowing letters,
see-through captions, blocks of lines set so tight that they touch, small
print, letters nearly as tall as the picture, faint text and pictures sent
too dark or washed out. ``render_varied`` draws those and returns the same
``TextItem`` labels: the string and the tight box of the visible letters.

Text that can't be told from its background is not drawn, so no label
points at something nobody could read.
"""
from __future__ import annotations

import math
import random
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from training.datagen import text as T

LUMA = np.array([0.299, 0.587, 0.114])
MIN_CONTRAST = 36.0  # RGB distance (byte units) of the letters from what surrounds them

_RIGS = ["IC-7300", "FT-991A", "TS-590", "IC-705", "FT-857D", "K3", "FTDX10", "TS-2000", "FT-818", "G90"]
_ANTS = ["DIPOLE", "YAGI", "VERTICAL", "EFHW", "LOOP", "HEXBEAM", "G5RV", "3 EL BEAM", "DELTA LOOP"]
_MODES = ["SCOTTIE 1", "MARTIN 1", "MARTIN M2", "ROBOT 36", "PD120", "PD 90", "SCOTTIE DX"]
_GREET = ["GOOD MORNING", "GOOD EVENING", "Good Afternoon", "HAPPY NEW YEAR", "MERRY CHRISTMAS",
          "HELLO WORLD", "BEST DX", "GUTEN TAG", "BUENOS DIAS", "BONJOUR", "CIAO", "SALUDOS", "GRACIAS",
          "MERCI", "DANKE", "73 Y BUENOS DX", "VY 73", "88", "BEST 73", "73 es GOOD DX", "Have a nice day",
          "Thank you for the QSO", "Thanks for picture", "NICE PICTURE", "Great copy", "Welcome"]


def content(rng: random.Random, call: str, other: str) -> str:
    """One line of what stations write, wider than ``text.phrase``."""
    r = rng.random
    name, city = rng.choice(T._NAMES), rng.choice(T._CITIES)
    makers = [
        (6, lambda: T.phrase(rng, call=call, other=other)),
        (5, lambda: T.short_phrase(rng, call)),
        (2, lambda: rng.choice([f"{call} {name}", f"{name} {call}", f"{call} - {name}", f"{call} {city}"])),
        (2, lambda: rng.choice([f"{other} de {call} {T.report(rng)}", f"TO {other}", f"{other} UR {rng.choice(['595', '59', '575'])} 73",
                                f"QSL {other}", f"{other} TNX RPT", f"HI {other}"])),
        (2, lambda: rng.choice(_GREET)),
        (1, lambda: rng.choice([f"RIG {rng.choice(_RIGS)}", f"{rng.choice(_RIGS)} {rng.choice([5, 10, 50, 100, 400])}W",
                                f"ANT: {rng.choice(_ANTS)}", rng.choice(_ANTS), f"PWR {rng.choice([5, 25, 100, 500])} W"])),
        (1, lambda: rng.choice([rng.choice(_MODES), "14.230 MHz", "7.171", "3.845 MHz", "21.340", "14.233", "20M SSTV", "40 METERS"])),
        (1, lambda: rng.choice([f"{rng.randint(-20, 38)}C {rng.randint(20, 99)}%", f"{rng.randint(10, 99)}F", f"WX {rng.choice(['SUNNY', 'RAIN', 'SNOW', 'CLOUDY'])}",
                                f"{rng.randint(1, 31)}-{rng.choice(['JAN', 'FEB', 'MAR', 'JUN', 'OCT', 'DEC'])}-{rng.randint(1998, 2027)}",
                                f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}{rng.choice(['', ' UTC', 'z', ':' + str(rng.randint(10, 59))])}"])),
        (1, lambda: rng.choice([f"#{rng.randint(1, 9999)}", f"NR {rng.randint(1, 999):03d}", f"CQ ZONE {rng.randint(1, 40)}", f"ITU {rng.randint(1, 75)}",
                                f"IOTA {rng.choice(['EU', 'NA', 'OC'])}-{rng.randint(1, 190):03d}", f"{rng.randint(1, 60)} m asl"])),
        (3, lambda: T.meme_caption(rng)),
    ]
    s = rng.choices([m for _, m in makers], weights=[w for w, _ in makers])[0]()
    q = r()
    s = s.lower() if q < 0.04 else s.title() if q < 0.10 else s.upper() if q < 0.45 else s
    if r() < 0.12:  # punctuation, which the labels keep and the reader learns to skip
        s += rng.choice(["!", "!!", "?", "...", ",", " !"])
    return s


@lru_cache(maxsize=1)
def _fonts() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the Windows fonts, the open display fonts), as paths under ``FONT_DIR``."""
    own = tuple(sorted({n for f in T.FONTS.values() for n in f}))
    ofl = tuple(sorted(f"ofl/{p.name}" for p in (T.FONT_DIR / "ofl").glob("*.ttf")))
    return own, ofl or own


def pick_font(rng: random.Random) -> str:
    own, ofl = _fonts()
    r = rng.random()
    if r < 0.35:
        return rng.choice(T.FONTS["heavy"] + T.FONTS["sans"])
    return rng.choice(own) if r < 0.5 else rng.choice(ofl)


# --------------------------------------------------------------------------
# Letter shapes
# --------------------------------------------------------------------------

def _line_mask(s: str, name: str, size: int, spacing: float, stretch: float) -> np.ndarray | None:
    """Coverage of the text (0-1), tight, drawn at twice ``size``."""
    f = T.font(name, size * 2)
    if abs(spacing) < 0.01:
        l, t, r, b = f.getbbox(s)
        im = Image.new("L", (max(1, r - l + 8), max(1, b - t + 8)), 0)
        ImageDraw.Draw(im).text((4 - l, 4 - t), s, font=f, fill=255)
    else:
        adv = [f.getlength(c) + spacing * size * 2 for c in s]
        t, b = f.getbbox(s)[1::2]
        im = Image.new("L", (int(sum(adv)) + size * 4 + 8, max(1, b - t + 8)), 0)
        d, x = ImageDraw.Draw(im), float(size)
        for c, a in zip(s, adv, strict=True):
            d.text((x, 4 - t), c, font=f, fill=255)
            x += a
    if stretch != 1.0:
        im = im.resize((max(1, int(im.width * stretch)), im.height), Image.BILINEAR)
    box = im.getbbox()
    return None if box is None else np.asarray(im.crop(box), np.float32) / 255.0


WARPS = ("none", "arc", "wave", "rise", "bulge", "taper", "slant", "rotate")


def _warp(m: np.ndarray, kind: str, rng: random.Random) -> np.ndarray:
    """``m`` bent as word art bends it. The bend is held to a share of the
    letter height, so the line's box still describes one line."""
    if kind == "none":
        return m
    h, w = m.shape
    pad = int(h * 0.8) + 2
    H, W = h + 2 * pad, w + 2 * pad
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x, y = xx - pad, yy - pad
    u = np.clip(x / max(1, w - 1), 0, 1) * 2 - 1  # -1..1 along the line
    k = rng.choice([-1, 1]) * rng.uniform(0.15, 0.6)
    if kind == "arc":
        y = y + k * h * (u * u - 0.5)
    elif kind == "wave":
        y = y + 0.6 * k * h * np.sin(u * math.pi * rng.uniform(1.0, 2.5) + rng.uniform(0, 6.28))
    elif kind == "rise":
        y = y + k * h * u * 0.6
    elif kind == "bulge":
        y = (y - h / 2) / (1 + 0.8 * k * (1 - 2 * u * u)) + h / 2
    elif kind == "taper":
        y = (y - h / 2) / (1 + 0.6 * k * u) + h / 2
    elif kind == "slant":
        x = x + k * (y - h / 2)
    else:  # rotate: up to 12 degrees, less for long lines
        a = math.copysign(min(math.radians(12), 0.9 * h / max(w, 1)) * rng.uniform(0.3, 1.0), k)
        cx, cy = w / 2, h / 2
        x, y = (np.cos(a) * (x - cx) + np.sin(a) * (y - cy) + cx,
                -np.sin(a) * (x - cx) + np.cos(a) * (y - cy) + cy)
    out = map_coordinates(m, [y, x], order=1, mode="constant")
    ys, xs = np.nonzero(out > 0.3)
    return m if ys.size == 0 else out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# --------------------------------------------------------------------------
# Fills and effects
# --------------------------------------------------------------------------

def _color(rng: random.Random) -> np.ndarray:
    if rng.random() < 0.5:  # what senders reach for first
        return np.array(rng.choice([(255, 255, 255), (0, 0, 0), (255, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 0),
                                    (0, 255, 255), (255, 0, 255), (255, 128, 0)]), np.float32)
    return np.array([rng.randint(0, 255) for _ in range(3)], np.float32)


def _fill(h: int, w: int, rng: random.Random, base: np.ndarray, kind: str | None = None) -> np.ndarray:
    """``(h, w, 3)``: flat, gradient, rainbow, stripes, chrome or texture."""
    kind = kind or rng.choices(["flat", "grad", "rainbow", "stripes", "chrome", "noise"], weights=[9, 5, 3, 1, 1, 1])[0]
    if kind == "flat":
        return np.broadcast_to(base, (h, w, 3)).copy()
    if kind == "rainbow":
        return np.asarray(T._rainbow(w, h, rng), np.float32)
    if kind == "noise":
        g = np.random.default_rng(rng.randrange(2**32)).standard_normal((h, w)).astype(np.float32)
        g = gaussian_filter(g, rng.uniform(1, 3))
        return np.clip(base + (g / (g.std() + 1e-6))[..., None] * rng.uniform(10, 40), 0, 255)
    y, x = np.linspace(0, 1, h)[:, None], np.linspace(0, 1, w)[None]
    t = np.broadcast_to(y if rng.random() < 0.7 else x, (h, w))
    c1 = _color(rng)
    if kind == "stripes":
        t = (np.floor(t * rng.randint(3, 10)) % 2).astype(np.float32)
    elif kind == "chrome":
        base, c1, t = np.full(3, 235.0), np.full(3, rng.uniform(40, 120)), np.abs(np.sin(t * math.pi * 1.5)) ** 2
    return (base + (c1 - base) * t[..., None]).astype(np.float32)


EFFECTS = ("plain", "outline", "double", "shadow", "soft_shadow", "extrude", "glow", "hollow", "box", "emboss")
_EFFECT_W = (6, 6, 2, 5, 2, 4, 2, 2, 4, 1)


def _shift(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    return np.roll(a, (dy, dx), (0, 1))  # the margin is wide enough that nothing wraps


def _grow(a: np.ndarray, r: int) -> np.ndarray:
    return maximum_filter(a, 2 * r + 1)


def _over(dst: np.ndarray, color: np.ndarray, a: np.ndarray) -> None:
    dst += (color - dst) * a[..., None]


def _paint(canvas: np.ndarray, m: np.ndarray, xy: tuple[int, int], rng: random.Random, look: dict,
           min_contrast: float) -> tuple[int, int, int, int] | None:
    """Draw coverage ``m`` at ``xy`` on ``canvas`` (float RGB) in place.
    ``None``, and nothing drawn, when it wouldn't stand out."""
    H, W = canvas.shape[:2]
    h, w = m.shape
    pad = max(4, int(0.3 * look["cap"]) + 2)
    x0, y0, x1, y1 = xy[0] - pad, xy[1] - pad, xy[0] + w + pad, xy[1] + h + pad
    a = np.pad(m, pad)
    region = np.zeros((*a.shape, 3), np.float32)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    sl = np.s_[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    region[sl] = canvas[cy0:cy1, cx0:cx1]
    before = region.copy()
    cap, fx, c2 = look["cap"], look["effect"], look["second"]
    k = max(1, round(cap * look["weight"]))
    sx, sy = look["dir"]
    if fx == "box":
        q = max(1, pad // 2)
        cover = np.zeros_like(a)
        cover[pad - q:pad + h + q, pad - q:pad + w + q] = look["box_alpha"]
        _over(region, c2, cover)
    elif fx == "shadow":
        _over(region, c2, _shift(a, sx * k, sy * k))
    elif fx == "soft_shadow":
        _over(region, c2, np.clip(gaussian_filter(_shift(a, sx * k, sy * k), k) * 1.5, 0, 1))
    elif fx == "extrude":
        for i in range(min(pad - 1, 2 * k), 0, -1):
            _over(region, c2, _shift(a, sx * i, sy * i))
    elif fx == "glow":
        _over(region, c2, np.clip(gaussian_filter(_grow(a, k), k) * 1.4, 0, 1))
    elif fx == "double":
        _over(region, look["third"], _grow(a, min(pad - 1, 2 * k + 1)))
        _over(region, c2, _grow(a, k))
    elif fx == "outline":
        _over(region, c2, _grow(a, k))
    elif fx == "emboss":
        _over(region, np.full(3, 250.0), _shift(a, -1, -1))
        _over(region, np.full(3, 15.0), _shift(a, 1, 1))
    ink = a
    if fx == "hollow":  # the rim only
        ink = np.clip(_grow(a, k) - a, 0, 1)
    _over(region, _fill(*a.shape, look["rng"](), look["color"], look.get("fill")), ink * look["alpha"])
    # Do the letters differ from what is right beside them?
    on, near = ink > 0.6, (_grow(a, max(2, k + 1)) > 0.3) & (ink < 0.2)
    if fx == "hollow":
        near = a > 0.8
    if on.sum() < 8 or near.sum() < 8:
        return None
    far = np.linalg.norm((region[on].mean(0) - region[near].mean(0)) * np.sqrt(3 * LUMA))
    if far < min_contrast or (cap < 14 and far < 2 * min_contrast):
        return None
    # A busy background hides letters of its own contrast.
    busy = float((before[near] @ LUMA).std())
    if fx in ("plain", "hollow") and far < 1.1 * busy:
        return None
    canvas[cy0:cy1, cx0:cx1] = region[sl]
    ys, xs = np.nonzero(ink > 0.35)
    bx = (int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + 1 + x0, int(ys.max()) + 1 + y0)
    return max(0, bx[0]), max(0, bx[1]), min(W, bx[2]), min(H, bx[3])


def _look(rng: random.Random, cap: int) -> dict:
    color = _color(rng)
    second = _color(rng)
    for _ in range(6):  # an outline or shadow is there to set the letters off
        if abs((color - second) @ LUMA) > 70:
            break
        second = _color(rng)
    seed = rng.randrange(2**32)
    return {"effect": rng.choices(EFFECTS, weights=_EFFECT_W)[0], "color": color, "second": second,
            "third": _color(rng), "weight": rng.uniform(0.04, 0.14), "cap": cap,
            "dir": rng.choice([(1, 1), (1, 1), (1, 1), (-1, 1), (1, -1), (0, 1)]),
            "alpha": 1.0 if rng.random() < 0.85 else rng.uniform(0.4, 0.9),
            "box_alpha": 1.0 if rng.random() < 0.6 else rng.uniform(0.3, 0.8),
            "rng": lambda: random.Random(seed)}


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------

def _shape(rng: random.Random, s: str, size: int, name: str, max_w: int, warp: str,
           spacing: float, stretch: float) -> tuple[np.ndarray, int] | None:
    """The bent letters at picture scale, shrunk to fit ``max_w``, and their font size."""
    for _ in range(4):
        m = _line_mask(s, name, size, spacing, stretch)
        if m is None:
            return None
        if m.shape[1] / 2 <= max_w:
            break
        size = int(size * 0.97 * max_w / (m.shape[1] / 2))
        if size < 7:
            return None
    else:
        return None
    m = _warp(m, warp, rng)
    h, w = max(1, round(m.shape[0] / 2)), max(1, round(m.shape[1] / 2))
    im = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BOX)
    return np.asarray(im, np.float32) / 255.0, size


def _levels(a: np.ndarray, rng: random.Random) -> np.ndarray:
    """The whole picture too dark, washed out, too vivid, grey or posterised."""
    kind = rng.choice(["gamma", "wash", "dark", "clip", "grey", "vivid", "poster"])
    if kind == "gamma":
        return 255 * (a / 255) ** math.exp(rng.uniform(-0.8, 0.8))
    if kind == "wash":
        lo = rng.uniform(30, 100)
        return lo + a * (rng.uniform(200, 255) - lo) / 255
    if kind == "dark":
        return a * rng.uniform(0.35, 0.7)
    if kind == "clip":
        return np.clip((a - 128) * rng.uniform(1.3, 2.2) + 128 + rng.uniform(-30, 30), 0, 255)
    y = (a @ LUMA)[..., None]
    if kind == "poster":
        n = rng.randint(3, 6)
        return np.round(a / 255 * n) / n * 255
    return np.clip(y + (a - y) * (rng.uniform(0, 0.4) if kind == "grey" else rng.uniform(1.4, 2.5)), 0, 255)


def _clear(box, placed: list, margin: int) -> bool:
    return not any(T._overlaps(box, p.box, margin) for p in placed)


def _place_one(canvas, rng, placed, call, other, lo: float, hi: float) -> None:
    H, W = canvas.shape[:2]
    size = int(math.exp(rng.uniform(math.log(lo), math.log(max(lo + 1, hi)))))
    name = pick_font(rng)
    s = T.short_phrase(rng, call) if size > H / 5 else content(rng, call, other)
    warp = "none" if rng.random() < 0.55 or size < 12 else rng.choice(WARPS[1:])
    got = _shape(rng, s, size, name, W - 6, warp, rng.uniform(-0.06, 0.3) if rng.random() < 0.25 else 0.0,
                 math.exp(rng.uniform(-0.45, 0.45)) if rng.random() < 0.3 else 1.0)
    if got is None or got[0].shape[0] > H - 4:
        return
    m, size = got
    h, w = m.shape
    x = rng.choice([rng.randint(1, 12), W - w - rng.randint(1, 12), (W - w) // 2, rng.randint(1, max(1, W - w - 1))])
    y = rng.choice([rng.randint(1, 14), H - h - rng.randint(1, 14), rng.randint(1, max(1, H - h - 1))])
    x, y = max(0, min(x, W - w)), max(0, min(y, H - h))
    if not _clear((x, y, x + w, y + h), placed, rng.choice([1, size // 6, size // 3])):
        return
    look = _look(rng, size)
    box = _paint(canvas, m, (x, y), rng, look, MIN_CONTRAST)
    if box is not None:
        placed.append(T.TextItem(s, box, f"{look['effect']}/{warp}", name, size))


def _place_block(canvas, rng, placed, call, other) -> None:
    """Two to six lines in one look, often so tight that they touch."""
    H, W = canvas.shape[:2]
    n = rng.randint(2, 6)
    size = rng.randint(9, max(10, int(H / (n + 1.5))))
    name, look = pick_font(rng), _look(rng, size)
    pitch, align = rng.uniform(0.98, 1.45), rng.choice(["left", "left", "centre", "right"])
    lines = []
    for _ in range(n):
        s = content(rng, call, other)
        got = _shape(rng, s, size, name, W - 10, "none", 0.0, 1.0)
        if got is not None and got[1] >= 0.6 * size:
            lines.append((s, *got))
    if len(lines) < 2:
        return
    bw = max(m.shape[1] for _, m, _ in lines)
    bh = int(sum(m.shape[0] for _, m, _ in lines) + (pitch - 1) * size * (len(lines) - 1))
    if bh > H - 4:
        return
    x, y = rng.randint(2, max(2, W - bw - 2)), rng.randint(1, max(1, H - bh - 1))
    if not _clear((x, y, x + bw, y + bh), placed, 2):
        return
    if look["effect"] in ("glow", "double", "extrude"):  # these would paint over the line above
        look["effect"] = "plain"
    if look["effect"] == "box":  # one card behind the block
        canvas[max(0, y - 4):y + bh + 4, max(0, x - 5):x + bw + 5] = look["second"]
        look["effect"] = "plain"
    recolour = rng.random() < 0.25
    for s, m, sz in lines:
        w = m.shape[1]
        lx = x + {"left": 0, "centre": (bw - w) // 2, "right": bw - w}[align]
        if recolour:
            look = {**look, "color": _color(rng)}
        box = _paint(canvas, m, (lx, y), rng, {**look, "cap": sz}, MIN_CONTRAST)
        if box is not None:
            placed.append(T.TextItem(s, box, f"block/{look['effect']}", name, sz))
        y += m.shape[0] + int((pitch - 1) * size)


def render_varied(img: Image.Image, rng: random.Random) -> list[T.TextItem]:
    """Draw varied lettering on ``img`` in place and return its labels."""
    W, H = img.size
    a = np.asarray(img.convert("RGB"), np.float32).copy()
    levels_first = rng.random() < 0.2
    if levels_first:
        a = _levels(a, rng).astype(np.float32)
    call, other = T.callsign(rng), T.callsign(rng)
    placed: list[T.TextItem] = []
    kind = rng.choices(["none", "scatter", "block", "hero", "both"], weights=[5, 42, 20, 18, 15])[0]
    if kind in ("hero", "both"):
        for _ in range(4):
            _place_one(a, rng, placed, call, other, H / 7, H / 2.4)
            if placed:
                break
    if kind in ("block", "both"):
        for _ in range(3):
            n = len(placed)
            _place_block(a, rng, placed, call, other)
            if len(placed) > n:
                break
    if kind in ("scatter", "hero"):
        for _ in range(rng.randint(2, 9)):
            _place_one(a, rng, placed, call, other, max(8.0, H / 32), H / 5)
    if not levels_first and rng.random() < 0.2 and placed:
        b = _levels(a, rng).astype(np.float32)
        if all(b[p.box[1]:p.box[3], p.box[0]:p.box[2]].std() > 14 for p in placed):
            a = b
    img.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
    if kind != "none" and rng.random() < 0.12:
        placed += T.render_stacked(img, rng, avoid=placed, n=1, call=call)
    return placed
