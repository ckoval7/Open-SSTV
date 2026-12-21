# SPDX-License-Identifier: GPL-3.0-or-later
"""Read columns of upright letters in SSTV pictures.

The strip reader processes a row of upright letters. The second reader
uses a rotated image of the entire column to check the strip reading.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from open_sstv.core import callsign
from open_sstv.ml import runtime as rt
from open_sstv.ml import textnet as tn

#: Weights for the stacked-letter finder.
STACK_FILE = "textnet_stack.npz"
#: Weights for upright letters arranged in a row.
STACK_REC_FILE = "textnet_stackrec.npz"
#: Weights for a whole column rotated anticlockwise.
STACK_DOWN_FILE = "textnet_stackdown.npz"
#: Input height in pixels for the finder.
STACK_H = 256
#: Detector grid spacing in scaled pixels.
S = tn.DET_STRIDE
#: Scaled pixels per unit of predicted edge distance.
REG = 16.0
#: Minimum centre score for a letter.
PEAK = 0.4
#: Minimum number of letters per column.
MIN_LETTERS = 2

Box = tuple[int, int, int, int]


StackWeights = tuple[rt.Weights, rt.Weights, rt.Weights]


def load_stack() -> StackWeights | None:
    """Return finder, strip, and column weights, or ``None`` if any file is missing."""
    w, rec, down = (tn._load(f) for f in (STACK_FILE, STACK_REC_FILE, STACK_DOWN_FILE))
    return None if w is None or rec is None or down is None else (w, rec, down)


def stack_maps(w: rt.Weights, rgb: NDArray) -> tuple[NDArray[np.float32], float]:
    """Locate stacked letters in ``rgb`` with finder weights ``w``.

    Return ``(maps, k)``, where ``k`` scales the image to ``STACK_H`` rows.
    The float32 maps have shape ``(5, h, w)`` on the detector grid. Each cell
    contains a centre score and distances to the left, top, right, and bottom
    edges in units of ``REG`` pixels.
    """
    from PIL import Image

    h, wd = rgb.shape[:2]
    k = STACK_H / h
    small = np.asarray(Image.fromarray(np.ascontiguousarray(rgb[..., :3])).resize(
        (max(S, round(wd * k)), STACK_H), Image.BILINEAR))
    relu = rt.relu
    x = tn.fit_crop(tn._planes(small), w["d1.weight"].shape[1])
    x = relu(tn._conv(w, "d1", x, stride=2, padding=1))
    x = relu(tn._conv(w, "d2", x, padding=1))
    x = relu(tn._conv(w, "d3", x, stride=2, padding=1))
    for i, d in enumerate(w.meta["dilations"]):
        x = x + relu(tn._conv(w, f"r{i}", x, padding=d, dilation=d))
    out = tn._conv(w, "head", x).astype(np.float32)
    out[0] = rt.sigmoid(out[0])
    return out, k


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Return intersection over union for boxes ``a`` and ``b``, or zero for an empty union."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def letters(maps: NDArray, k: float, shape: tuple[int, int],
            peak: float = PEAK) -> list[tuple[Box, float]]:
    """Return ``(box, score)`` pairs in descending order of centre score.

    Use ``maps`` and scale ``k`` from ``stack_maps``. Include peaks at or
    above ``peak`` and clip boxes to the original ``shape`` (height, width).
    """
    from scipy import ndimage

    c = maps[0]
    top = (c == ndimage.maximum_filter(c, size=3)) & (c >= peak)
    found: list[tuple[tuple[float, ...], float]] = []
    for i, j in zip(*np.nonzero(top), strict=True):
        cy, cx = (i + 0.5) * S, (j + 0.5) * S
        lft, tp, rgt, bot = (max(0.0, float(v)) * REG for v in maps[1:5, i, j])
        found.append(((cx - lft, cy - tp, cx + rgt, cy + bot), float(c[i, j])))
    found.sort(key=lambda f: -f[1])
    kept: list[tuple[tuple[float, ...], float]] = []
    for box, s in found:
        if all(_iou(box, b) < 0.3 for b, _ in kept):
            kept.append((box, s))
    h, w = shape
    out = []
    for (x0, y0, x1, y1), s in kept:
        box = (max(0, math.floor(x0 / k)), max(0, math.floor(y0 / k)),
               min(w, math.ceil(x1 / k)), min(h, math.ceil(y1 / k)))
        if box[2] - box[0] >= 2 and box[3] - box[1] >= 4:
            out.append((box, s))
    return out


def columns(found: list[tuple[Box, float]], min_letters: int = MIN_LETTERS,
            max_gap: float = 1.2) -> list[list[tuple[Box, float]]]:
    """Group ``found`` box and score pairs into columns in top-to-bottom order.

    Return lists of at least ``min_letters`` aligned letters of similar height.
    ``max_gap`` limits the gap in units of the preceding letter's height.
    """
    left = sorted(found, key=lambda f: f[0][1])
    out = []
    used = [False] * len(left)
    for i in range(len(left)):
        if used[i]:
            continue
        used[i] = True
        col = [left[i]]
        while True:
            (x0, y0, x1, y1), _ = col[-1]
            h, cx = y1 - y0, (x0 + x1) / 2
            best = None
            for j in range(len(left)):
                if used[j]:
                    continue
                (a0, b0, a1, b1), _ = left[j]
                hj = b1 - b0
                gap = b0 - y1
                wmax = max(x1 - x0, a1 - a0)
                if (abs((a0 + a1) / 2 - cx) <= 0.5 * wmax and -0.3 * h <= gap <= max_gap * h
                        and max(h, hj) <= 1.6 * min(h, hj) and (best is None or gap < best[0])):
                    best = (gap, j)
            if best is None:
                break
            used[best[1]] = True
            col.append(left[best[1]])
        if len(col) >= min_letters:
            out.append(col)
    return out


def strip(rgb: NDArray, column: Sequence[tuple[Box, float]]) -> tuple[NDArray[np.uint8], Box]:
    """Arrange the letters in ``column`` from left to right.

    Return a padded uint8 RGB strip and its inner box. Each ``(box, score)``
    pair locates a letter in ``rgb``. Supply a nonempty column in reading order.
    """
    from PIL import Image

    boxes = [b for b, _ in column]
    hh = max(8, int(np.median([b[3] - b[1] for b in boxes])))
    tiles = []
    edge = []
    for x0, y0, x1, y1 in boxes:
        t = rgb[y0:y1, x0:x1, :3]
        if t.size == 0:
            continue
        w = max(2, round(t.shape[1] * hh / t.shape[0]))
        tile = Image.fromarray(np.ascontiguousarray(t)).resize((w, hh), Image.BILINEAR)
        tiles.append(np.asarray(tile))
        edge += [t[0], t[-1], t[:, 0], t[:, -1]]
    bg = np.median(np.concatenate(edge), axis=0).astype(np.uint8) if edge else np.zeros(3, np.uint8)
    gap = max(1, round(0.1 * hh))
    pad = max(2, round(0.3 * hh))
    width = sum(t.shape[1] for t in tiles) + gap * max(0, len(tiles) - 1)
    out = np.empty((hh + 2 * pad, width + 2 * pad, 3), np.uint8)
    out[:] = bg
    x = pad
    for t in tiles:
        out[pad:pad + hh, x:x + t.shape[1]] = t
        x += t.shape[1] + gap
    return out, (pad, pad, pad + width, pad + hh)


#: CTC class index for a space, with zero reserved for the blank.
_SPACE = tn.CHARSET.index(" ") + 1


def _spaced(text: str) -> str:
    """Return ``text`` with one space at the best split if the grammar score improves."""
    best, score = text, callsign.score(text)
    for i in range(1, len(text)):
        t = f"{text[:i]} {text[i:]}"
        s = callsign.score(t)
        if s > score + 1e-9:
            best, score = t, s
    return best


def read_down(rgb: NDArray, box: Box, down: rt.Weights, beam: int = 12) -> str:
    """Read ``box`` in ``rgb`` with whole-column weights ``down``.

    Return unspaced text in top-to-bottom order. ``beam`` sets the search width.
    """
    x0, y0, x1, y1 = box
    m = math.ceil(0.6 * (x1 - x0))
    px0, py0 = max(0, x0 - m), max(0, y0 - m)
    px1, py1 = min(rgb.shape[1], x1 + m), min(rgb.shape[0], y1 + m)
    patch = np.ascontiguousarray(np.rot90(np.asarray(rgb)[py0:py1, px0:px1, :3]))
    pw = px1 - px0
    turned = (y0 - py0, pw - (x1 - px0), y1 - py0, pw - (x0 - px0))
    logp = tn.read_logits(down, tn.crop_line(patch, turned)).copy()
    logp[:, _SPACE] = -np.inf
    return tn.rerank(tn.beam_search(logp, beam=beam))[0]


def _agree(text: str, other: str) -> bool:
    """Return whether ``other`` matches the strip reading ``text``.

    The whole-column reading may omit one copy of a doubled letter.
    """
    if other == text:
        return True
    return any(text[i] == text[i + 1] and text[:i] + text[i + 1:] == other
               for i in range(len(text) - 1))


def _doubted(text: str, chars: tuple[float, ...], other: str) -> tuple[float, ...]:
    """Lower character confidence where ``text`` differs from ``other``.

    Return the scores in ``chars`` with mismatches below ``SURE_CHAR``.
    Ignore spaces in ``text`` and leave scores unchanged if lengths differ.
    """
    letters = [i for i, c in enumerate(text) if c != " "]
    if len(letters) != len(other):
        return chars
    out = list(chars)
    for i, c in zip(letters, other, strict=True):
        if c != text[i]:
            out[i] = min(out[i], 0.5 * tn.SURE_CHAR)
    return tuple(out)


def read_column(rgb: NDArray, column: Sequence[tuple[Box, float]],
                rec: rt.Weights | tuple[rt.Weights, ...], *, down: rt.Weights | None = None,
                beam: int = 12, known_calls: Sequence[str] = (), likely_calls: Sequence[str] = (),
                recent_calls: Sequence[str] = ()) -> tn.TextRead | None:
    """Read a nonempty ``column`` of box and score pairs from ``rgb``.

    Use strip weights ``rec`` (one model or a tuple) and search width ``beam``.
    ``known_calls`` contains station ID calls, ``likely_calls`` logbook calls,
    and ``recent_calls`` recent callsigns. Use optional weights ``down`` to
    check the strip reading when no call confirms it.

    Return a ``TextRead`` spanning the column, or ``None`` for empty text.
    """
    s, inner = strip(rgb, column)
    logp = tn.read_logits(rec, tn.crop_line(s, inner)).copy()
    logp[:, _SPACE] = -np.inf
    text, lp, _ = tn.rerank(tn.beam_search(logp, beam=beam))
    if not text:
        return None
    match = prior = None
    if known_calls:
        alt, alt_lp, match = tn.apply_ids(logp, text, lp, known_calls)
        if match is not None and " " not in alt:
            text, lp = alt, alt_lp
        else:
            match = None
    chars = tn.char_confidence(logp, text)
    if match is not None:
        chars = (1.0,) * len(text)
    elif likely_calls or recent_calls:
        alt, alt_lp, prior = tn.apply_priors(logp, text, lp, chars, likely_calls, recent_calls)
        sure = math.exp(alt_lp / len(alt)) >= tn.PRIOR_CONFIDENT
        if prior is not None and " " not in alt and sure:
            text, lp = alt, alt_lp
            chars = (1.0,) * len(text) if text == prior else tn.char_confidence(logp, text)
        else:
            prior = None
    shown = _spaced(text)
    if shown != text:
        i = shown.index(" ")
        chars = (*chars[:i], 1.0, *chars[i:])
    boxes = [b for b, _ in column]
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes),
           max(b[2] for b in boxes), max(b[3] for b in boxes))
    confidence = float(math.exp(lp / len(text)))
    if down is not None and match is None and prior is None:
        other = read_down(rgb, box, down, beam)
        if not _agree(text, other):
            confidence = min(confidence, 0.99 * tn.CONFIDENT)
            chars = _doubted(shown, tuple(chars), other)
    return tn.TextRead(shown, box, confidence, float(lp),
                       float(callsign.score(shown)), tn.weakest(logp), match, tuple(chars), prior)


def read_stacked(rgb: NDArray, weights: StackWeights | None = None,
                 **calls: Sequence[str]) -> list[tn.TextRead]:
    """Return the nonempty column readings for ``rgb``.

    Supply ``weights`` in ``load_stack`` order or omit them to load the models.
    Return an empty list if any model is missing. Pass ``known_calls``,
    ``likely_calls``, and ``recent_calls`` through ``calls`` to ``read_column``.
    """
    weights = weights or load_stack()
    if weights is None:
        return []
    w, rec, down = weights
    rgb = np.asarray(rgb)
    maps, k = stack_maps(w, rgb)
    out = []
    for col in columns(letters(maps, k, rgb.shape[:2])):
        r = read_column(rgb, col, rec, down=down, **calls)
        if r is not None:
            out.append(r)
    return out


__all__ = ["MIN_LETTERS", "PEAK", "STACK_DOWN_FILE", "STACK_FILE", "STACK_H", "STACK_REC_FILE",
           "StackWeights", "columns", "letters", "load_stack", "read_column", "read_down",
           "read_stacked", "stack_maps", "strip"]
