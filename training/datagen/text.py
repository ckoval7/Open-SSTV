"""Ham-radio text for training images: strings, fonts and on-air styles.

Strings follow what SSTV pictures carry: callsigns, "CQ ... DE ...", reports,
grids, names, "73", program banners, and meme captions. The styles copy what
we decoded on air (meme_sources): MMSSTV's rainbow letters with a drop shadow,
3-D extruded gold or blue lettering, plain bold serif, white Impact with a
black outline, mono text on a black bar, and small banner text.

``render_text`` draws onto an RGB image and returns each item's string and
tight box, so labels are exact.
"""
from __future__ import annotations

import os
import random
import string
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from training.common import DATA

FONT_DIR = Path(os.environ.get("OPEN_SSTV_FONTS", DATA / "fonts"))

# Families by role; names are files in FONT_DIR (Windows fonts, local only).
FONTS = {
    "heavy": ["ariblk.ttf", "impact.ttf", "arialbd.ttf", "verdanab.ttf", "tahomabd.ttf",
              "COOPBL.TTF", "BROADW.TTF", "framd.ttf", "bahnschrift.ttf", "trebucbd.ttf"],
    "serif": ["timesbd.ttf", "times.ttf", "timesbi.ttf", "georgiab.ttf", "georgia.ttf",
              "cambriab.ttf", "palab.ttf", "constanb.ttf"],
    "sans": ["arial.ttf", "arialbd.ttf", "verdana.ttf", "tahoma.ttf", "segoeui.ttf",
             "segoeuib.ttf", "calibri.ttf", "calibrib.ttf", "trebuc.ttf", "micross.ttf",
             "corbelb.ttf", "candarab.ttf", "lsans.ttf"],
    "mono": ["cour.ttf", "courbd.ttf", "consola.ttf", "consolab.ttf", "lucon.ttf"],
    "fancy": ["comicbd.ttf", "comic.ttf", "BRADHITC.TTF", "JOKERMAN.TTF", "SHOWG.TTF",
              "STENCIL.TTF", "javatext.ttf"],
    "meme": ["impact.ttf"],
}


@lru_cache(maxsize=512)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / name
    if not path.exists():  # fall back to whatever is there
        path = next(FONT_DIR.glob("*.tt[fc]"))
    return ImageFont.truetype(str(path), size)


# --------------------------------------------------------------------------
# Strings
# --------------------------------------------------------------------------

# Common ITU prefixes heard on SSTV (weights roughly follow activity).
_PREFIXES = (
    ["K"] * 10 + ["W"] * 8 + ["N"] * 6 + ["AA", "AB", "AC", "AD", "AE", "AF", "AG", "AI", "AJ", "AK", "KA",
     "KB", "KC", "KD", "KE", "KF", "KG", "KI", "KJ", "KK", "KN", "KO", "KM", "WA", "WB", "WD", "N"]
    + ["VE", "VA", "VE", "VA", "VO", "VY"] * 2
    + ["G", "M", "2E", "GM", "GW", "MW", "MM", "EI", "F", "DL", "DK", "DJ", "DO", "DB", "ON", "PA", "PD",
       "OZ", "SM", "LA", "OH", "ES", "YL", "LY", "SP", "SQ", "OK", "OM", "HA", "YO", "LZ", "SV", "I", "IZ",
       "IK", "IW", "EA", "EB", "CT", "HB9", "OE", "S5", "9A", "E7", "YU", "UA", "R", "RA", "UR", "UT",
       "4X", "A6", "JA", "JH", "JR", "JE", "HL", "DS", "BV", "BG", "BH", "VU", "YB", "9M2", "DU", "HS",
       "VK", "ZL", "ZS", "PY", "PU", "LU", "CX", "CE", "XE", "CO", "HK", "YV", "KP4", "KH6", "KL7", "VP9"]
)
_NAMES = ["Ron", "Bob", "Jim", "Mike", "Dave", "John", "Tom", "Bill", "Steve", "Joe", "Rick",
          "Gary", "Ed", "Frank", "Hans", "Peter", "Luis", "Jose", "Yuri", "Ken", "Sam", "Al",
          "Corey", "Pat", "Chris", "Andy", "Max", "Leo", "Ray", "Don", "Walt", "Gus"]
_CITIES = ["OHIO", "TEXAS", "MAINE", "OREGON", "ONTARIO", "QUEBEC", "BERLIN", "MADRID",
           "TOKYO", "SYDNEY", "LONDON", "PARIS", "ROME", "KYIV", "OSLO", "LIMA", "AUSTIN",
           "DENVER", "BOSTON", "MIAMI", "SEATTLE", "TORONTO", "CHICAGO"]
_WORDS = (
    "the of and to in is you that it he was for on are as with his they at be this have from or "
    "one had by word but not what all were we when your can said there use an each which she do how "
    "their if will up other about out many then them these so some her would make like him into time "
    "has look two more write go see number no way could people my than first water been call who oil "
    "its now find long down day did get come made may part over new sound take only little work know "
    "place year live me back give most very after thing our just name good sentence man think say great "
    "where help through much before line right too mean old any same tell boy follow came want show also "
    "around form three small set put end does another well large must big even such because turn here why "
    "ask went men read need land different home us move try kind hand picture again change off play spell "
    "air away animal house point page letter mother answer found study still learn should america world "
    "monday hump coffee cat dog squirrel pizza radio antenna signal noise propagation contest weekend "
    "christmas merry happy holidays best wishes greetings friend"
).split()


def callsign(rng: random.Random) -> str:
    p = rng.choice(_PREFIXES)
    # Prefixes such as KL7, HB9 or 9M2 already carry the call-area digit.
    digit = "" if p[-1].isdigit() else str(rng.randint(0, 9))
    n = rng.choices([1, 2, 3], weights=[1, 4, 5])[0]
    if p in ("K", "W", "N") and rng.random() < 0.5:
        n = rng.choice([2, 3])
    suffix = "".join(rng.choice(string.ascii_uppercase) for _ in range(n))
    call = p + digit + suffix
    if rng.random() < 0.04:
        call += rng.choice(["/P", "/M", "/QRP", "/" + str(rng.randint(0, 9))])
    return call


def grid(rng: random.Random) -> str:
    g = rng.choice("ABCDEFGHIJKLMNOPQR") + rng.choice("ABCDEFGHIJKLMNOPQR") + f"{rng.randint(0, 99):02d}"
    return g + (rng.choice("abcdefghijklmnopqrstuvwx") + rng.choice("abcdefghijklmnopqrstuvwx")
                if rng.random() < 0.4 else "")


def report(rng: random.Random) -> str:
    r = rng.choice(["595", "59", "5x9", "575", "585", "395", "495", "57", "58", "599"])
    return rng.choice([r, f"UR {r}", f"RSV {r}", f"RST {r}", f"{r} TNX", f"UR RPT {r}"])


def meme_caption(rng: random.Random) -> str:
    n = rng.randint(2, 7)
    return " ".join(rng.choice(_WORDS) for _ in range(n)).upper()


def zero(s: str, rng: random.Random, p: float = 0.35) -> str:
    """Hams often write zero with a slash; the label keeps what is drawn."""
    return s.replace("0", "Ø") if rng.random() < p else s


def phrase(rng: random.Random, call: str | None = None, other: str | None = None) -> str:
    c = call or callsign(rng)
    o = other or callsign(rng)
    choices = [
        (c, 8), (f"CQ {c}", 3), (f"CQ CQ DE {c}", 3), (f"CQ de {c}", 3), ("CQ SSTV", 2),
        (f"DE {c}", 3), (f"{o} DE {c}", 3), (f"{o} de {c}", 2), (report(rng), 3), ("73", 2),
        (f"73 DE {c}", 2), ("TNX QSO", 1), ("TNX FER QSO", 1), (f"TNX {rng.choice(_NAMES).upper()}", 1),
        (f"OP {rng.choice(_NAMES)}", 1), (f"Op: {rng.choice(_NAMES)}", 1), (grid(rng), 2),
        (f"GRID {grid(rng)}", 1), (f"QTH {rng.choice(_CITIES)}", 1), ("CQ DX", 1), ("DX", 1),
        (f"De {c} {rng.choice(_NAMES)}", 2), ("MMSSTV Ver 1.13", 1), ("Open-SSTV", 1),
        (f"{rng.randint(1, 12)}/{rng.randint(1, 28)}/2026", 1), (f"{rng.randint(0, 23):02d}{rng.randint(0, 59):02d} UTC", 1),
        (meme_caption(rng), 4),
    ]
    s = rng.choices([t for t, _ in choices], weights=[w for _, w in choices])[0]
    return zero(s, rng)


# --------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------

@dataclass
class TextItem:
    text: str
    box: tuple[int, int, int, int]   # x0, y0, x1, y1 (inclusive-exclusive) in image pixels
    style: str
    font: str
    size: int
    #: A stacked item (letters one under another): each letter's glyph box,
    #: top to bottom. ``text`` keeps its word spaces; the letters do not.
    letters: tuple[tuple[int, int, int, int], ...] = ()


def _rainbow(w: int, h: int, rng: random.Random) -> Image.Image:
    """Per-letter-ish hue sweep, like MMSSTV's rainbow text."""
    hue0, span = rng.random(), rng.uniform(0.6, 1.6)
    x = np.linspace(0, 1, w)[None, :] * span + hue0 + np.linspace(0, 0.15, h)[:, None]
    hsv = np.stack([(x % 1.0) * 255, np.full_like(x, 230), np.full_like(x, 255)], -1)
    return Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")


def _vgradient(w: int, h: int, c0, c1) -> Image.Image:
    t = np.linspace(0, 1, h)[:, None, None]
    g = (1 - t) * np.array(c0)[None, None] + t * np.array(c1)[None, None]
    return Image.fromarray(np.repeat(g, w, 1).astype(np.uint8))


def _rand_color(rng: random.Random, bright: bool | None = None) -> tuple[int, int, int]:
    if bright is None:
        return tuple(rng.randint(0, 255) for _ in range(3))
    lo, hi = (140, 255) if bright else (0, 110)
    return tuple(rng.randint(lo, hi) for _ in range(3))


STYLES = ["rainbow_shadow", "extrude", "plain", "meme", "bar", "banner", "outline", "emboss"]
_STYLE_W = [5, 3, 4, 3, 2, 1, 3, 1]
_STYLE_FONTS = {
    "rainbow_shadow": ["heavy", "sans"], "extrude": ["serif", "heavy"], "plain": ["serif", "sans", "fancy"],
    "meme": ["meme"], "bar": ["mono", "sans"], "banner": ["sans", "mono"], "outline": ["heavy", "sans", "serif"],
    "emboss": ["heavy", "serif"],
}


def _draw_one(img: Image.Image, text: str, xy: tuple[int, int], fnt: ImageFont.FreeTypeFont,
              style: str, rng: random.Random) -> tuple[int, int, int, int]:
    """Draw ``text`` with its top-left near ``xy``; return the glyph box."""
    W, H = img.size
    l, t, r, b = fnt.getbbox(text)
    tw, th = r - l, b - t
    pad = max(2, th // 3)
    # Text mask on its own canvas, so effects compose cleanly.
    mw, mh = tw + 4 * pad, th + 4 * pad
    mask = Image.new("L", (mw, mh), 0)
    ImageDraw.Draw(mask).text((2 * pad - l, 2 * pad - t), text, font=fnt, fill=255)
    ox, oy = xy[0] - 2 * pad, xy[1] - 2 * pad

    def paste(fill: Image.Image | tuple, m: Image.Image, dx: int = 0, dy: int = 0) -> None:
        if isinstance(fill, tuple):
            fill = Image.new("RGB", m.size, fill)
        img.paste(fill, (ox + dx, oy + dy), m)

    if style == "rainbow_shadow":
        d = max(1, th // 12)
        paste((rng.randint(0, 40),) * 3, mask, d, d)
        paste(_rainbow(mw, mh, rng), mask)
    elif style == "extrude":
        depth = max(2, th // 8)
        c_side = _rand_color(rng, bright=False)
        for k in range(depth, 0, -1):
            paste(c_side, mask, k, k)
        c0, c1 = rng.choice([((255, 240, 80), (230, 140, 0)), ((120, 200, 255), (20, 60, 200)),
                             ((255, 255, 255), (180, 180, 180)), ((255, 120, 60), (200, 20, 20))])
        paste(_vgradient(mw, mh, c0, c1), mask)
    elif style == "plain":
        paste(_rand_color(rng), mask)
    elif style == "meme":
        k = max(3, (th // 10) * 2 + 1)
        paste((0, 0, 0), mask.filter(ImageFilter.MaxFilter(k)))
        paste((255, 255, 255), mask)
    elif style == "outline":
        k = max(3, (th // 14) * 2 + 1)
        paste(_rand_color(rng), mask.filter(ImageFilter.MaxFilter(k)))
        paste(_rand_color(rng), mask)
    elif style == "emboss":
        d = max(1, th // 10)
        paste((10, 10, 10), mask.filter(ImageFilter.MaxFilter(3)), d, d)
        paste(_rand_color(rng, bright=False), mask)
    elif style in ("bar", "banner"):
        bg = (0, 0, 0) if style == "bar" else _rand_color(rng, bright=rng.random() < 0.5)
        fg = (255, 255, 255) if style == "bar" else _rand_color(rng, bright=sum(bg) < 380)
        ImageDraw.Draw(img).rectangle([xy[0] - pad, xy[1] - pad, xy[0] + tw + pad, xy[1] + th + pad], fill=bg)
        paste(fg, mask)
    # Glyph box from the mask (shadows and outlines stay outside the label box).
    bb = mask.getbbox() or (0, 0, 1, 1)
    x0, y0, x1, y1 = bb[0] + ox, bb[1] + oy, bb[2] + ox, bb[3] + oy
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def _overlaps(a, b, margin: int = 2) -> bool:
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0] or a[3] + margin <= b[1] or b[3] + margin <= a[1])


def short_phrase(rng: random.Random, call: str) -> str:
    """The few words big on-air lettering says: a callsign, CQ, DE, 73."""
    choices = [(call, 6), (f"CQ {call}", 3), ("CQ SSTV", 3), (f"DE {call}", 3), ("73", 2),
               ("CQ DX", 1), ("CQ", 1), ("SSTV", 1), (f"73 DE {call}", 1), ("QSL", 1)]
    s = rng.choices([t for t, _ in choices], weights=[w for _, w in choices])[0]
    return zero(s, rng)


#: Style weights for big lettering (``render_text(big=True)``): the bold,
#: coloured styles big on-air text uses.
BIG_STYLE_W = [6, 4, 2, 2, 0, 0, 5, 1]


def stacked_phrase(rng: random.Random, call: str) -> str:
    """What SSTV pictures stack down an edge: mostly the callsign."""
    choices = [(call, 8), ("CQ SSTV", 3), ("CQ", 1), ("SSTV", 1), (f"CQ {call}", 1),
               (f"DE {call}", 1), ("73", 1), ("CQ DX", 1), ("QSL", 1)]
    s = rng.choices([t for t, _ in choices], weights=[w for _, w in choices])[0]
    return zero(s, rng)


#: Styles for stacked letters (no bars: a bar behind each letter is rare).
_STACK_STYLES = ["rainbow_shadow", "extrude", "plain", "meme", "outline", "emboss"]
_STACK_W = [4, 3, 5, 3, 4, 1]


def render_stacked(img: Image.Image, rng: random.Random, avoid: list[TextItem] = (),
                   n: int = 1, call: str | None = None) -> list[TextItem]:
    """Draw ``n`` stacked items (upright letters one under another, as
    "KG5JJ" down a picture's edge) on ``img`` in place, clear of ``avoid``."""
    W, H = img.size
    call = call or callsign(rng)
    placed: list[TextItem] = []
    for _ in range(n * 8):
        if len(placed) >= n:
            break
        text = stacked_phrase(rng, call)
        letters = text.replace(" ", "")
        style = rng.choices(_STACK_STYLES, weights=_STACK_W)[0]
        fam = rng.choice(_STYLE_FONTS[style])
        if fam != "meme" and rng.random() < 0.6:
            fam = "heavy"
        fname = rng.choice(FONTS[fam])
        pitch_k = rng.uniform(1.05, 1.5)  # letter pitch over letter height
        hi = min(H / 4, 0.97 * H / (len(letters) * pitch_k))
        lo = max(8, H / 16)
        if hi < lo:
            continue
        size = int(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        fnt = font(fname, size)
        boxes = [fnt.getbbox(c) for c in letters]
        cap = max(b[3] - b[1] for b in boxes)
        widths = [b[2] - b[0] for b in boxes]
        col_w, pitch = max(widths), max(cap + 1, int(cap * pitch_k))
        col_h = pitch * (len(letters) - 1) + cap
        if col_h > H - 4 or col_w > W // 3:
            continue
        x = rng.choices([rng.randint(2, 14), W - col_w - rng.randint(2, 14),
                         rng.randint(2, max(3, W - col_w - 2))], weights=[4, 4, 2])[0]
        y = rng.choice([rng.randint(2, 16), (H - col_h) // 2 + rng.randint(-8, 8),
                        rng.randint(2, max(3, H - col_h - 2))])
        x, y = max(0, min(x, W - col_w)), max(0, min(y, H - col_h))
        guess = (x, y, x + col_w, y + col_h)
        if any(_overlaps(guess, p.box, margin=size // 3) for p in (*avoid, *placed)):
            continue
        centred = rng.random() < 0.8
        out = []
        for i, (c, b) in enumerate(zip(letters, boxes, strict=True)):
            lx = x + ((col_w - (b[2] - b[0])) // 2 if centred else 0)
            # Letters sit on a shared top line; short ones (like "-") centre in it.
            ly = y + i * pitch + (cap - (b[3] - b[1])) // 2
            out.append(_draw_one(img, c, (lx, ly), fnt, style, rng))
        box = (min(b[0] for b in out), min(b[1] for b in out),
               max(b[2] for b in out), max(b[3] for b in out))
        placed.append(TextItem(text, box, style, fname, size, tuple(out)))
    return placed


def render_text(img: Image.Image, rng: random.Random, n: int | None = None,
                min_px: int = 9, max_px: int | None = None,
                big: bool = False) -> list[TextItem]:
    """Draw ``n`` text items (default 0–5) on ``img`` in place.

    ``big``: short strings (``short_phrase``) in ``BIG_STYLE_W`` styles,
    the heavy fonts preferred.
    """
    W, H = img.size
    max_px = max_px or H // 4
    if n is None:
        n = rng.choices(range(6), weights=[1, 3, 4, 3, 2, 1])[0]
    call = callsign(rng)  # one station per picture, repeated like real ones
    placed: list[TextItem] = []
    for _ in range(n * 6):
        if len(placed) >= n:
            break
        style = rng.choices(STYLES, weights=BIG_STYLE_W if big else _STYLE_W)[0]
        fam = rng.choice(_STYLE_FONTS[style])
        if big and fam != "meme" and rng.random() < 0.6:
            fam = "heavy"
        fname = rng.choice(FONTS[fam])
        text = short_phrase(rng, call) if big else phrase(rng, call=call)
        if style == "meme":
            text = text.upper()
        size_hi = max_px if style not in ("banner", "bar") else max(min_px + 1, H // 12)
        size = int(np.exp(rng.uniform(np.log(min_px), np.log(max(min_px + 1, size_hi)))))
        fnt = font(fname, size)
        l, t, r, b = fnt.getbbox(text)
        tw, th = r - l, b - t
        if tw > W - 4:  # shrink to fit, or try another string
            size = int(size * (W - 8) / tw)
            if size < min_px:
                continue
            fnt = font(fname, size)
            l, t, r, b = fnt.getbbox(text)
            tw, th = r - l, b - t
        # Real layouts favour edges and corners; meme captions sit top/bottom, centred.
        if style == "meme":
            x = (W - tw) // 2 + rng.randint(-4, 4)
            y = rng.choice([rng.randint(2, H // 8), rng.randint(H - H // 6 - th, H - th - 2)])
        else:
            x = rng.choice([rng.randint(2, 12), W - tw - rng.randint(2, 12), rng.randint(2, max(3, W - tw - 2))])
            y = rng.choice([rng.randint(2, 14), H - th - rng.randint(2, 14), rng.randint(2, max(3, H - th - 2))])
        x, y = max(0, min(x, W - tw)), max(0, min(y, H - th))
        guess = (x, y, x + tw, y + th)
        if any(_overlaps(guess, p.box, margin=size // 3) for p in placed):
            continue
        box = _draw_one(img, text, (x, y), fnt, style, rng)
        placed.append(TextItem(text, box, style, fname, size))
    return placed
