"""Pictures laid out as stations really send them (``make_data --profile onair``).

``wordart.render_varied`` covers what lettering can look like; this covers
what it usually does. The layouts were drawn up from a few hundred pictures
received on 20, 40 and 10 m, mostly made with MMSSTV and its relatives:

- ``corner``: a photo with one callsign in a corner, perhaps a greeting;
- ``cq``: "CQSSTV" at the top, the callsign at the bottom right;
- ``reply``: the other station's call and report at the top left, a framed
  copy of its picture, the sender's call at the bottom right;
- ``card``: a few centred lines on black, white, colour bars or a photo;
- ``note``: several short messages in mixed colours;
- ``table``: a propagation or station table.

Most also carry the program's thin header bar. Callsigns and wording are
random; none is copied from a received picture.
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageFilter

from training.datagen import text as T
from training.datagen import wordart as A

ARIAL, COMIC = "arialbd.ttf", "comicbd.ttf"
_USUAL = [ARIAL] * 6 + ["ariblk.ttf"] * 2 + [COMIC] * 3 + ["timesbd.ttf"] * 2 + [
    "timesbi.ttf", "times.ttf", "verdanab.ttf", "tahomabd.ttf", "georgiab.ttf", "COOPBL.TTF", "impact.ttf",
    "trebucbd.ttf", "calibrib.ttf", "courbd.ttf", "STENCIL.TTF", "arial.ttf"]
_VIVID = [(255, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 255),
          (255, 0, 128), (255, 160, 0), (0, 0, 0), (0, 128, 0), (128, 0, 128)]
_BARS = [((255, 170, 110), (255, 215, 130)), ((0, 220, 220), (60, 235, 110)), ((0, 0, 0), (0, 0, 0)),
         ((255, 255, 60), (255, 240, 60)), ((90, 90, 255), (200, 160, 255)), ((255, 255, 255), (220, 220, 220))]
_PROGRAMS = ["MMSSTV Ver 1.13"] * 6 + ["MMSSTV Ver 1.13.3 YONIQ", "MMSSTV YONIQ 1.13", "MMSSTV Ver 1.11", "ChromaPIX",
                                       "RX-SSTV", "Open-SSTV", "MSSTV"]
_HELLO = ["Good Morning", "GOOD MORNING", "Good Morning all", "Good afternoon", "Good Evening", "Good night", "TEST",
          "TESTING", "TESTING 123", "Merry Christmas", "Happy New Year", "Hello", "QRT", "QRZ", "QRZ QRZ", "CQ DX",
          "Replay", "Nice picture", "Good signals", "Strong signal", "TNX for the call", "Thanks", "QSB", "QRM",
          "Great copy", "Weak signal", "PSE K", "Who is there", "Anybody out there", "Monitoring", "Calling CQ"]
_LAYOUTS = {"corner": 30, "cq": 18, "reply": 20, "card": 14, "note": 12, "table": 6}


def _color(rng: random.Random, near: np.ndarray) -> np.ndarray:
    """A vivid colour that stands off from ``near`` most of the time."""
    c = np.array(rng.choice(_VIVID), np.float32)
    for _ in range(4):
        if np.abs((c - near) @ A.LUMA) > 60 or rng.random() < 0.15:
            break
        c = np.array(rng.choice(_VIVID), np.float32)
    return c


def _look(rng: random.Random, cap: int, near: np.ndarray, effect: str | None = None, fill: str | None = None,
          color=None) -> dict:
    c = np.array(color, np.float32) if color is not None else _color(rng, near)
    dark = np.zeros(3, np.float32)
    white = np.full(3, 255, np.float32)
    fx = effect or rng.choices(["plain", "outline", "shadow", "extrude", "far_shadow"], weights=[5, 5, 7, 2, 3])[0]
    far = fx == "far_shadow"
    if fx == "outline":
        second = white if (c @ A.LUMA) < 150 else dark
    elif far:  # MMSSTV's 3-D shadow: a second colour, well offset
        second = np.array(rng.choice([(120, 120, 120), (0, 0, 255), (60, 120, 255), (0, 90, 160), (0, 0, 0), (200, 200, 200)]),
                          np.float32)
    else:
        second = dark if rng.random() < 0.8 else np.array(rng.choice(_VIVID), np.float32)
    seed = rng.randrange(2**32)
    return {"effect": "shadow" if far and rng.random() < 0.5 else "extrude" if far else fx, "color": c, "second": second,
            "third": white, "weight": rng.uniform(0.10, 0.2) if far else rng.uniform(0.04, 0.1), "cap": cap,
            "dir": (1, 1) if rng.random() < 0.8 else rng.choice([(-1, 1), (1, -1), (-1, -1)]), "alpha": 1.0,
            "box_alpha": 1.0, "fill": fill or "flat", "rng": lambda: random.Random(seed)}


class _Page:
    def __init__(self, a: np.ndarray, rng: random.Random) -> None:
        self.a, self.rng, self.items = a, rng, []
        self.bare = a.astype(np.uint8)  # before any lettering, for ``inset``
        self.H, self.W = a.shape[:2]

    def put(self, s: str, size: float, x: str | int, y: str | int, font: str | None = None, top: int = 0,
            max_w: float = 0.98, **look) -> tuple[int, int, int, int] | None:
        """Draw ``s``. ``x``: "l", "c", "r" or a column; ``y``: "t", "m", "b" or a row."""
        rng, name = self.rng, font or rng_font(self.rng)
        slant = "slant" if rng.random() < 0.12 and size > 14 else "none"
        got = A._shape(rng, s, max(8, int(size)), name, int(self.W * max_w), slant, 0.0,
                       rng.uniform(0.8, 1.25) if rng.random() < 0.15 else 1.0)
        if got is None:
            return None
        m, sz = got
        h, w = m.shape
        if h > self.H - top - 2:
            return None
        g = rng.randint(1, 10)
        px = {"l": g, "c": (self.W - w) // 2, "r": self.W - w - g}[x] if isinstance(x, str) else x
        py = {"t": top + g // 2 + 1, "m": (self.H - h) // 2, "b": self.H - h - g}[y] if isinstance(y, str) else y
        px, py = max(0, min(px, self.W - w)), max(top, min(py, self.H - h))
        box = (px, py, px + w, py + h)
        if any(T._overlaps(box, p.box, 1) for p in self.items):
            return None
        near = self.a[py:py + h, px:px + w].reshape(-1, 3).mean(0)
        k = _look(rng, sz, near, **look)
        out = A._paint(self.a, m, (px, py), rng, k, A.MIN_CONTRAST)
        if out is not None:
            self.items.append(T.TextItem(s, out, f"onair/{k['effect']}/{k['fill']}", name, sz))
        return box

    def header(self, call: str) -> int:
        """The program's bar along the top; returns its height."""
        rng = self.rng
        h = max(9, round(self.H * rng.uniform(0.05, 0.07)))
        c0, c1 = (np.array(c, np.float32) for c in rng.choice(_BARS))
        self.a[:h] = c0 + (c1 - c0) * np.linspace(0, 1, self.W, dtype=np.float32)[None, :, None]
        font = rng.choice([ARIAL, ARIAL, "arial.ttf", "timesbd.ttf", "tahomabd.ttf"])
        ink = (255, 255, 0) if c0.sum() < 60 else rng.choice([(0, 0, 200), (200, 0, 0), (0, 0, 0), (120, 0, 60)])
        right = rng.choice(_PROGRAMS) if rng.random() < 0.65 else rng.choice(
            [rng.choice(T._CITIES), f"OP: {rng.choice(T._NAMES).upper()}", f"{rng.choice(T._NAMES)} {T.grid(rng)}"])
        fx = rng.choice(["plain", "plain", "outline"])
        for s, x in ((call, 2), (right, "r")):
            got = A._shape(rng, s, int(h * 0.95), font, int(self.W * 0.62), "none", 0.0, 1.0)
            if got is None:
                continue
            m, sz = got
            px = 2 if x == 2 else self.W - m.shape[1] - 3
            box = A._paint(self.a, m, (px, max(0, (h - m.shape[0]) // 2)), rng,
                           _look(rng, sz, c0, effect=fx, color=ink), A.MIN_CONTRAST)
            if box is not None:
                self.items.append(T.TextItem(s, box, "onair/header", font, sz))
        return h

    def inset(self, top: int) -> None:
        """A framed small picture, usually a noisy one that was just received."""
        rng, H, W = self.rng, self.H, self.W
        w = int(W * rng.uniform(0.25, 0.5))
        h = int(w * 0.78)
        x = rng.choice([4, W - w - 6, rng.randint(4, W - w - 6)])
        y = rng.randint(max(top, H // 4), max(top, H // 4, H - h - H // 8))
        if y + h + 3 > H or any(T._overlaps((x, y, x + w, y + h), p.box, 4) for p in self.items):
            return
        small = np.asarray(Image.fromarray(self.bare).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                           .filter(ImageFilter.GaussianBlur(3)).resize((w, h)), np.float32)
        g = np.random.default_rng(rng.randrange(2**32))
        small = np.clip(small + g.normal(0, rng.choice([5, 40, 90]), small.shape), 0, 255)
        self.a[y - 2:y + h + 2, x - 2:x + w + 2] = rng.choice([255, 220, 0])
        self.a[y:y + h, x:x + w] = small


def rng_font(rng: random.Random) -> str:
    return rng.choice(_USUAL) if rng.random() < 0.8 else A.pick_font(rng)


def _call(rng: random.Random) -> str:
    c = T.callsign(rng)
    if rng.random() < 0.15:
        c = f"{rng.choice(['VK', 'VK', 'ZL'])}{rng.randint(1, 8)}" + "".join(
            rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.choice([2, 3, 3])))
    return T.zero(c.lower() if rng.random() < 0.03 else c, rng, 0.25)


def _background(a: np.ndarray, rng: random.Random, plain_p: float) -> np.ndarray:
    if rng.random() >= plain_p:
        return a
    H, W = a.shape[:2]
    kind = rng.choice(["black", "black", "white", "colour", "bars", "fade"])
    if kind == "bars":
        cols = np.array([(255, 255, 255), (255, 255, 0), (0, 255, 255), (0, 255, 0), (255, 0, 255), (255, 0, 0),
                         (0, 0, 255), (0, 0, 0)], np.float32)
        return np.repeat(cols[np.arange(W) * 8 // W][None], H, 0).copy()
    c = {"black": (0, 0, 0), "white": (255, 255, 255)}.get(kind) or rng.choice([(0, 0, 90), (0, 60, 0), (90, 0, 0), (255, 255, 0),
                                                                              (60, 60, 60), (0, 90, 140)])
    out = np.full_like(a, 1.0) * np.array(c, np.float32)
    if kind == "fade":
        out = out * np.linspace(0.3, 1.6, H, dtype=np.float32)[:, None, None]
    return np.clip(out, 0, 255)


def _hello(rng: random.Random, name: str) -> str:
    s = rng.choice(_HELLO)
    return f"{s} {name}" if rng.random() < 0.25 else s


def render_onair(img: Image.Image, rng: random.Random) -> list[T.TextItem]:
    """Lay ``img`` out in place as a typical transmission; returns its labels."""
    a = np.asarray(img.convert("RGB"), np.float32).copy()
    kind = rng.choices(list(_LAYOUTS), weights=list(_LAYOUTS.values()))[0]
    a = _background(a, rng, {"card": 0.7, "note": 0.5, "table": 0.9, "cq": 0.2}.get(kind, 0.05))
    p = _Page(a, rng)
    H = p.H
    me, other, name = _call(rng), _call(rng), rng.choice(T._NAMES)
    top = p.header(me) if rng.random() < {"reply": 0.75, "cq": 0.6}.get(kind, 0.3) else 0
    rainbow = "rainbow" if rng.random() < 0.6 else None
    big = H * rng.uniform(0.11, 0.2)
    if kind == "corner":
        p.put(rng.choice([me] * 6 + [f"de {me}", f"CQ {me}", f"CQ de {me}"]), H * rng.uniform(0.08, 0.18),
              rng.choice("rrrrlc"), rng.choice("bbbbt"), top=top)
        if rng.random() < 0.4:
            p.put(_hello(rng, name), H * rng.uniform(0.07, 0.13), rng.choice("lcr"), rng.choice("ttb"), top=top)
    elif kind == "cq":
        red = rng.random() < 0.6
        p.put(rng.choice(["CQSSTV", "CQSSTV", "CQ SSTV", "CQ CQ SSTV", "CQ DX", "CQ - SSTV"]), big * 1.2, rng.choice("llc"), "t", top=top,
              font=COMIC if red else None, effect="outline" if red else None, color=(255, 0, 0) if red else None)
        if rng.random() < 0.3:
            p.put(rng.choice([rng.choice(T._CITIES), _hello(rng, name), T.grid(rng), f"Op {name}"]), big * 0.8, "c", "m", top=top)
        p.put(rng.choice([me, me, me, f"de {me}"]), big, rng.choice("rrrc"), "b", top=top, fill=rainbow,
              **({"font": ARIAL} if rng.random() < 0.7 else {}))
    elif kind == "reply":
        f = ARIAL if rng.random() < 0.7 else rng_font(rng)
        fx = rng.choice(["plain", "shadow", "shadow", "far_shadow", "outline"])
        b = p.put(rng.choice([other, other, other, f"To {other}", f"{other} de {me}"]), big, "l", "t", f, top, fill=rainbow, effect=fx)
        rsv = rng.choice(["595", "595", "595", "575", "555", "585", "495", "59", "344", "RSV 595", "UR 595", "599"])
        if b:
            p.put(rsv, big * rng.uniform(0.8, 1.0), b[0], b[3] + rng.randint(2, 6), f, top, fill=rainbow, effect=fx)
        p.put(rng.choice([me, me, me, f"de {me}"]), big, rng.choice("rrrc"), "b", f, top, fill=rainbow, effect=fx)
        if rng.random() < 0.65:
            p.inset(top)
        if rng.random() < 0.25:
            p.put(rng.choice(["73", f"TNX {name}", f"Hi {name}", _hello(rng, name)]), big * 0.7, rng.choice("lr"), "m", top=top)
    elif kind in ("card", "note"):
        same, align = rng.random() < 0.6, "c" if kind == "card" else rng.choice("lc")
        f, n = rng_font(rng), rng.randint(2, 4) if kind == "card" else rng.randint(3, 7)
        lines = [me, rng.choice(["CQ SSTV", "CQSSTV", "CQ - SSTV", _hello(rng, name)])] if kind == "card" else [
            rng.choice([f"{other} de {me}", me, f"{other} {rng.choice(['595', '575'])} de {me}"]), _hello(rng, name)]
        while len(lines) < n:
            lines.append(rng.choice([rng.choice(T._CITIES), name, _hello(rng, name), A.content(rng, me, other), T.grid(rng),
                                     f"{rng.choice([10, 25, 50, 100])} WATTS", rng.choice(A._ANTS), rng.choice(A._RIGS)]))
        if rng.random() < 0.4:
            rng.shuffle(lines)
        slot = (H - top - 6) / n
        for i, s in enumerate(lines):
            size = slot * rng.uniform(0.5, 0.95)
            p.put(s, size, align, top + 3 + int(slot * i + (slot - size) / 2), f if same else None, top)
    else:
        f = rng.choice(["consolab.ttf", "courbd.ttf", "lucon.ttf", ARIAL, "tahomabd.ttf"])
        n = rng.randint(5, 9)
        slot = (H - top - 4) / n
        size = slot * rng.uniform(0.6, 0.9)
        conds = rng.random() < 0.6
        p.put(rng.choice(["HF Conditions", "Band Conditions", "Solar Data", f"{me} STATION", "Space WX"]), size, "c", top + 2, f, top,
              effect="plain")
        for i in range(1, n):
            y = top + 2 + int(slot * i)
            if conds:
                row = [rng.choice(["80m-40m", "30m-20m", "17m-15m", "12m-10m", "Band", "160m", "6m"]),
                       rng.choice(["Poor", "Fair", "Good", "Day"]), rng.choice(["Poor", "Fair", "Good", "Night"])]
            else:
                row = [rng.choice(["SFI", "SN", "A", "K", "X-Ray", "Aurora", "RIG", "ANT", "PWR", "TEMP", "QTH", "GRID"]),
                       rng.choice([str(rng.randint(0, 300)), f"C{rng.randint(1, 9)}.{rng.randint(0, 9)}", rng.choice(A._RIGS), T.grid(rng)])]
            for k, s in enumerate(row):
                p.put(s, size, int(p.W * (0.03 + k * (0.33 if conds else 0.4))), y, f, top, effect="plain", max_w=0.35)
    img.paste(Image.fromarray(np.clip(p.a, 0, 255).astype(np.uint8)))
    if kind in ("corner", "cq") and rng.random() < 0.12:
        p.items += T.render_stacked(img, rng, avoid=p.items, n=1, call=me)
    return p.items
