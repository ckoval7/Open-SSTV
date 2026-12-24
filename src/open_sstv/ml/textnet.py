# SPDX-License-Identifier: GPL-3.0-or-later
"""TextNet: find and read the text on a decoded SSTV picture.

Two small convolutional models, trained in ``training/textnet`` and run
here in NumPy:

- the **detector** maps the picture (R, G, B, luma) to a text heatmap at a
  quarter of its resolution; connected regions of the heatmap are the text
  lines;
- the **recognizer** reads one line, scaled to ``CROP_H`` rows, into a
  sequence of character probabilities (CTC: one column per four pixels,
  with a blank class between characters).

Readings are decoded by a CTC beam search whose candidates are reranked by
the callsign grammar (``open_sstv.core.callsign``), so ``K1FRA`` wins over
``KIFRA`` when the picture leaves the two close. The models only read: they
never change the picture.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING

import numpy as np

from open_sstv.core import callsign
from open_sstv.ml import runtime as rt

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from open_sstv.ml.audio_planes import AudioPlanes

# Index 0 is the CTC blank. Lower case is read as upper case; Ø is the
# slashed zero some templates draw.
CHARSET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-.:Ø"
N_CLASSES = len(CHARSET) + 1
CROP_H = 32
MAX_CROP_W = 1024
REC_STRIDE = 4  # crop pixels per recognizer column
REC_IN_AUDIO = 4 + 9 + 2  # picture, audio planes (``ml.audio_planes``), two flags
DET_STRIDE = 4  # picture pixels per detector cell
DET_IN_AUDIO = 4 + 3 * 4 + 6 + 2  # picture, ``AudioPlanes.dense``, two flags (see ``det_input``)
DET_THRESHOLD = 0.5
BOX_EDGE: float | None = None  # map level a box's top and bottom are drawn at (``boxes_from_map``)
EDGE_UNIT = 16.0  # pixels per unit of the edge model's outputs
EDGE_REACH = 48.0  # a cell says where a line's left or right end is only from this near
MERGE_GAP = 0.8  # of the line height: word spaces are 0.3-0.6
GRAMMAR_WEIGHT = 1.0
# Without audio planes, a reading at or above this confidence is shown as
# read; below it, as a guess. With them, ``CONFIDENT_LINE`` decides.
CONFIDENT = 0.90
#: ... and has at least this many characters (spaces aside). On the card
#: corpus and meme_sources (421 confident reads), 19 of the 24 two- and
#: three-character ones matched no text in the picture: small marks the
#: detector boxed, read as "73" or "RON". Every confident read of four or
#: more characters was on a real line.
MIN_CONFIDENT_CHARS = 4
#: With audio planes, a line is confident when it is right with at least
#: this probability, judged with two more reads of it: one from the audio
#: planes alone and one from the picture alone (``line_probability``). On
#: 125 on-air pictures kept out of tuning, 97 callsigns that cleared it were
#: right and 3 wrong (``training/textnet/onair_set.py``).
CONFIDENT_LINE = 0.9
#: Lines under this confidence are not worth the two extra reads.
SECOND_READ_MIN = 0.5
#: ``line_probability``'s logistic weights: the reading's confidence; for the
#: audio-only read its confidence if it agrees, its similarity, and
#: whether it agrees; the same for the picture-only read; the length; and a
#: constant. Fitted on 2,435 generated validation lines, none from the card
#: or on air (training/textnet/fit_confidence.py).
LINE_WEIGHTS = (
    1.49,
    0.295, -0.139, 0.237,
    0.348, -0.118, 0.19,
    -1.942, -1.138,
)
#: A character scoring below this (``char_confidence``) is shown as "?".
#: On validation reads, characters at or above it were right 97.5 % of
#: the time, and it kept 83 % of the right ones.
SURE_CHAR = 0.7
#: A line that is not confident is still shown, with its unsure
#: characters marked, when at least ``MIN_CONFIDENT_CHARS`` of its
#: characters and this share of them are sure.
SHOW_SHARE = 0.6
#: A station-ID call may replace a word within this many edits of it ...
ID_EDITS = 2
#: ... when the picture supports the call to within this many nats of the
#: reading (calibrated in training/textnet/id_prior_study.py).
ID_MARGIN = 4.0
#: A recent callsign (the user's own, stations heard lately:
#: ``recent_calls``) may change one character the reader was unsure of
#: (below ``SURE_CHAR``) when the picture supports the call to within
#: this many nats of the reading ...
PRIOR_MARGIN = 1.0
#: ... and a recent or likely call (the log: ``likely_calls``) vouches for
#: a line that reads as it, at least this well. On the card corpus, with
#: the card's calls among 2,000 random ones, none was vouched for wrongly
#: (training/textnet/prior_study.py).
PRIOR_CONFIDENT = 0.6
REC_FILES = ("textnet_rec.npz", "textnet_rec2.npz")  # an ensemble; missing files are skipped
DET_FILE = "textnet_det.npz"
EDGE_FILE = "textnet_edges.npz"  # line edges (``edge_maps``); the finder's own boxes without it
LINE_SPLIT = 0.3  # of the text height: cells whose lines' middles differ more are separate lines
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


@dataclass(frozen=True)
class TextRead:
    """One line of text found on a picture."""

    text: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive) in picture pixels
    confidence: float  # mean per-character probability of the reading, 0–1
    log_prob: float  # CTC log-likelihood of the reading
    grammar: float  # callsign.score of the reading
    weakest: float  # lowest probability among the characters on the best path, 0–1
    id_match: str | None = None  # a station-ID callsign this line agrees with
    chars: tuple[float, ...] = ()  # each character's probability (``char_confidence``)
    prior_match: str | None = None  # a likely callsign (``read_line``) that vouches for this line
    right: float | None = None  # the line's probability of being right (``line_probability``)

    @property
    def confident(self) -> bool:
        """True when a station ID or a likely call confirms the reading, or it has
        ``MIN_CONFIDENT_CHARS`` characters and clears ``CONFIDENT_LINE``
        (``CONFIDENT`` without audio planes).

        Show other readings as guesses or not at all.
        """
        if self.id_match is not None or self.prior_match is not None:
            return True
        sure = self.confidence >= CONFIDENT if self.right is None else self.right >= CONFIDENT_LINE
        return sure and len(self.text.replace(" ", "")) >= MIN_CONFIDENT_CHARS

    @property
    def marked(self) -> str:
        """The reading with each character below ``SURE_CHAR`` replaced by "?".

        A confident line is shown as read: on validation, its characters
        below ``SURE_CHAR`` were still right 90 % of the time, against 46 %
        in other lines.
        """
        if self.confident or len(self.chars) != len(self.text):
            return self.text
        return "".join(c if c == " " or p >= SURE_CHAR else "?"
                       for c, p in zip(self.text, self.chars, strict=True))

    @property
    def shown(self) -> bool:
        """True for a confident line, or one with enough sure characters to
        show with the rest marked (``marked``)."""
        if self.confident:
            return True
        letters = [p for c, p in zip(self.text, self.chars, strict=False) if c != " "]
        sure = sum(p >= SURE_CHAR for p in letters)
        return bool(letters) and sure >= MIN_CONFIDENT_CHARS and sure >= SHOW_SHARE * len(letters)


def encode_label(text: str) -> list[int]:
    """Class indices of ``text`` (upper-cased); characters outside the set are dropped."""
    return [CHARSET.index(c) + 1 for c in " ".join(text.upper().split()) if c in CHARSET]


def label_ok(text: str) -> bool:
    """True when every character of ``text`` is in the set (apart from case)."""
    return all(c in CHARSET for c in " ".join(text.upper().split()))


def _planes(rgb: NDArray) -> NDArray[np.float32]:
    """``(H, W, 3)`` uint8 to ``(4, H, W)`` float32: R, G, B, luma, each scaled to ±0.5."""
    x = rgb[..., :3].astype(np.float32) / 255.0
    lum = x @ _LUMA
    return np.concatenate([x.transpose(2, 0, 1), lum[None]], 0) - 0.5


def crop_line(rgb: NDArray, box: tuple[int, int, int, int],
              audio: AudioPlanes | None = None) -> NDArray[np.float32]:
    """The recognizer's input for ``box``: ``(C, CROP_H, W)``, W a multiple of ``REC_STRIDE``.

    The box is padded by a quarter of its height on each side, clipped to
    the picture and scaled to ``CROP_H`` rows, keeping the aspect ratio.
    C is 4 (R, G, B, luma) without ``audio`` (``ml.audio_planes``, on the
    picture's grid), and ``REC_IN_AUDIO`` with it: then the audio planes
    follow, cut and scaled the same way, and two flags (audio from an RGB
    mode, from a YCrCb mode). ``fit_crop`` adapts a crop to a model.
    """
    from PIL import Image

    h_img, w_img = rgb.shape[:2]
    x0, y0, x1, y1 = box
    h = max(1, y1 - y0)
    p = max(1, round(0.25 * h))
    x0, x1 = max(0, x0 - p), min(w_img, x1 + p)
    y0, y1 = max(0, y0 - p), min(h_img, y1 + p)
    patch = rgb[y0:y1, x0:x1, :3]
    if patch.size == 0:
        patch = np.zeros((1, 1, 3), np.uint8)
    scale = CROP_H / patch.shape[0]
    w = round(patch.shape[1] * scale / REC_STRIDE) * REC_STRIDE
    w = int(np.clip(w, REC_STRIDE * 4, MAX_CROP_W))
    img = Image.fromarray(np.ascontiguousarray(patch)).resize((w, CROP_H), Image.BILINEAR)
    planes = _planes(np.asarray(img))
    if audio is None:
        return planes
    cut = audio.cut(y0, y1, x0, x1)
    extra = [_resize_plane(a, w) for a in (*cut.hi, *cut.lo)]
    flags = np.zeros((2, CROP_H, w), np.float32)
    flags[int(audio.ycc)] = 1.0
    return np.concatenate([planes, np.stack(extra), flags])


def _resize_plane(a: NDArray, w: int) -> NDArray[np.float32]:
    from PIL import Image

    if a.size == 0:
        return np.zeros((CROP_H, w), np.float32)
    img = Image.fromarray(np.ascontiguousarray(a, dtype=np.float32))  # mode "F"
    return np.asarray(img.resize((w, CROP_H), Image.BILINEAR), np.float32)


def fit_crop(crop: NDArray, n_in: int) -> NDArray[np.float32]:
    """``crop`` with ``n_in`` channels: audio planes dropped for a picture-only
    model, zeros (no audio) added for an audio model."""
    c = crop.shape[0]
    if c == n_in:
        return crop
    if c > n_in:
        return crop[:n_in]
    return np.concatenate([crop, np.zeros((n_in - c, *crop.shape[1:]), np.float32)])


# --------------------------------------------------------------------------
# Forward passes (layer for layer as training/textnet/model.py)
# --------------------------------------------------------------------------

def _conv(w: rt.Weights, name: str, x: NDArray, **kw) -> NDArray:
    return rt.conv2d(x, w[f"{name}.weight"], w[f"{name}.bias"], **kw)


def recognize_logits(w: rt.Weights, crop: NDArray) -> NDArray[np.float32]:
    """Recognizer: ``(C, CROP_H, W)`` to log-probabilities ``(W / REC_STRIDE, N_CLASSES)``.

    ``crop`` is fitted to the model's input channels (``fit_crop``).
    """
    relu = rt.relu
    crop = fit_crop(crop, w["c1.weight"].shape[1])
    x = relu(_conv(w, "c1", crop, padding=1))
    x = rt.max_pool2d(x, 2)
    x = relu(_conv(w, "c2", x, padding=1))
    x = rt.max_pool2d(x, 2)
    x = relu(_conv(w, "c3", x, padding=1))
    x = relu(_conv(w, "c4", x, padding=1))
    x = rt.max_pool2d(x, (2, 1))
    x = relu(_conv(w, "c5", x, padding=1))
    x = rt.max_pool2d(x, (2, 1))
    x = relu(_conv(w, "c6", x, padding=(0, 1)))  # (C, 1, T): the height is gone
    seq = x[None, :, 0]  # (1, C, T)
    for i, d in enumerate(w.meta["dilations"]):
        seq = seq + relu(rt.conv1d(seq, w[f"t{i}.weight"], w[f"t{i}.bias"], padding=d, dilation=d))
    logits = rt.linear(seq[0].T, w["out.weight"], w["out.bias"])
    m = logits.max(-1, keepdims=True)
    return (logits - m - np.log(np.exp(logits - m).sum(-1, keepdims=True))).astype(np.float32)


def det_input(rgb: NDArray, audio: AudioPlanes | None = None) -> NDArray[np.float32]:
    """The detector's input: ``(C, H, W)``, C 4 (R, G, B, luma) without
    ``audio`` and ``DET_IN_AUDIO`` with it: then the audio planes on the
    picture's grid (``AudioPlanes.dense``) and two flags as in ``crop_line``."""
    planes = _planes(rgb)
    if audio is None:
        return planes
    h, w = planes.shape[1:]
    flags = np.zeros((2, h, w), np.float32)
    flags[int(audio.ycc)] = 1.0
    return np.concatenate([planes, audio.dense(h, w), flags])


def detect_map(w: rt.Weights, rgb: NDArray,
               audio: AudioPlanes | None = None) -> NDArray[np.float32]:
    """Detector: ``(H, W, 3)`` picture (and its audio planes) to text
    probability per ``DET_STRIDE`` cell."""
    return rt.sigmoid(_fcn(w, fit_crop(det_input(rgb, audio), w["d1.weight"].shape[1]))[0])


def edge_maps(w: rt.Weights, rgb: NDArray,
              audio: AudioPlanes | None = None) -> NDArray[np.float32]:
    """Predict distances from each cell centre to the four edges of its text line.

    ``w`` contains the edge model weights. ``rgb`` is an ``(H, W, 3)`` uint8 picture.
    ``audio`` supplies its audio planes for a model trained with them.

    Return a float32 array of shape ``(4, h, w)`` on the detector grid. The channels
    give left, top, right, and bottom distances in units of ``EDGE_UNIT`` pixels.

    Raises:
        KeyError: If ``w`` lacks a required tensor or the dilation list.
    """
    return _fcn(w, fit_crop(det_input(rgb, audio), w["d1.weight"].shape[1]))


def _fcn(w: rt.Weights, x: NDArray) -> NDArray[np.float32]:
    relu = rt.relu
    x = relu(_conv(w, "d1", x, stride=2, padding=1))
    x = relu(_conv(w, "d2", x, padding=1))
    x = relu(_conv(w, "d3", x, stride=2, padding=1))
    for i, d in enumerate(w.meta["dilations"]):
        x = x + relu(_conv(w, f"r{i}", x, padding=d, dilation=d))
    return _conv(w, "head", x)


# --------------------------------------------------------------------------
# Boxes from the heatmap
# --------------------------------------------------------------------------

def refine_box(box: tuple[int, int, int, int], prob: NDArray, edges: NDArray,
               shape: tuple[int, int], threshold: float = DET_THRESHOLD
               ) -> tuple[int, int, int, int]:
    """Fit a line box to the predicted letter edges.

    ``box`` is (left, top, right, bottom) in pixels. ``shape`` is the picture's
    (height, width). Use cells in the ``(h, w)`` probability map ``prob`` above
    ``threshold`` and their distances in ``edges``, the output of ``edge_maps``.

    Return the fitted pixel box in the same order. Keep the original if no cells
    qualify or either dimension falls below 35% of its original size.
    """
    x0, y0, x1, y1 = box
    s = DET_STRIDE
    r0, r1, c0, c1 = y0 // s, -(-y1 // s), x0 // s, -(-x1 // s)
    ys, xs = np.nonzero(prob[r0:r1, c0:c1] > threshold)
    if not len(ys):
        return box
    ys, xs = ys + r0, xs + c0
    cy, cx = (ys + 0.5) * s, (xs + 0.5) * s
    d = edges[:, ys, xs] * EDGE_UNIT
    top, bottom = float(np.median(cy - d[1])), float(np.median(cy + d[3]))
    near = min(EDGE_REACH, max(2.0 * s, float(y1 - y0)))
    a, b = cx < cx.min() + near, cx > cx.max() - near
    left, right = float(np.median((cx - d[0])[a])), float(np.median((cx + d[2])[b]))
    out = (max(0, round(left)), max(0, round(top)),
           min(shape[1], round(right)), min(shape[0], round(bottom)))
    if out[3] - out[1] < 0.35 * (y1 - y0) or out[2] - out[0] < 0.35 * (x1 - x0):
        return box
    return out


def lines_from_maps(prob: NDArray, edges: NDArray, shape: tuple[int, int],
                    threshold: float = DET_THRESHOLD, min_cells: int = 3
                    ) -> list[tuple[tuple[int, int, int, int], float]]:
    """Separate adjacent text lines by their predicted vertical centres.

    ``prob`` is the ``(h, w)`` text probability map and ``edges`` is the output of
    ``edge_maps`` on the same grid. ``shape`` is the picture's (height, width) in pixels.
    Each group must contain at least ``min_cells`` cells with probability above ``threshold``.

    Return a list of (box, score) pairs after merging nearby words. Each box gives
    (left, top, right, bottom) in pixels. Scores are mean cell probabilities,
    weighted by box area when merging.
    """
    from scipy import sparse
    from scipy.sparse import csgraph

    on = prob > threshold
    n = int(on.sum())
    if n == 0:
        return []
    s = DET_STRIDE
    idx = np.full(on.shape, -1)
    idx[on] = np.arange(n)
    cy = (np.arange(on.shape[0])[:, None] + 0.5) * s
    mid = cy + (edges[3] - edges[1]) * EDGE_UNIT / 2
    height = np.maximum((edges[3] + edges[1]) * EDGE_UNIT, 4.0)
    pairs = []
    for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                 ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        near = np.abs(mid[a] - mid[b]) <= LINE_SPLIT * np.minimum(height[a], height[b])
        k = on[a] & on[b] & near
        pairs.append(np.stack([idx[a][k], idx[b][k]]))
    i, j = np.concatenate(pairs, axis=1)
    graph = sparse.coo_matrix((np.ones(len(i)), (i, j)), (n, n))
    _, lab = csgraph.connected_components(graph, directed=False)
    ys, xs = np.nonzero(on)
    out = []
    for g in range(lab.max() + 1):
        gy, gx = ys[lab == g], xs[lab == g]
        if len(gy) < min_cells:
            continue
        cells = np.zeros_like(prob)
        cells[gy, gx] = 1.0
        rough = (int(gx.min()) * s, int(gy.min()) * s, min(shape[1], (int(gx.max()) + 1) * s),
                 min(shape[0], (int(gy.max()) + 1) * s))
        out.append((refine_box(rough, cells, edges, shape), float(prob[gy, gx].mean())))
    return merge_boxes(out)


def merge_boxes(boxes: list[tuple[tuple[int, int, int, int], float]], gap: float = MERGE_GAP
                ) -> list[tuple[tuple[int, int, int, int], float]]:
    """Join boxes on the same row whose gap is under ``gap`` × their height (split words)."""
    out = sorted(boxes, key=lambda b: b[0][0])
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                (a, sa), (b, sb) = out[i], out[j]
                h = min(a[3] - a[1], b[3] - b[1])
                overlap = min(a[3], b[3]) - max(a[1], b[1])
                dx = max(a[0], b[0]) - min(a[2], b[2])
                if overlap >= 0.6 * h and dx <= gap * max(a[3] - a[1], b[3] - b[1]):
                    wa, wb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
                    box = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    out[i] = (box, (sa * wa + sb * wb) / max(1, wa + wb))
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return out


def boxes_from_map(prob: NDArray, shape: tuple[int, int], threshold: float = DET_THRESHOLD,
                   min_cells: int = 3, edge: float | None = None
                   ) -> list[tuple[tuple[int, int, int, int], float]]:
    """Connected regions of ``prob`` above ``threshold`` as picture boxes with their mean score.

    Regions on one row separated by less than a word space are joined
    (``merge_boxes``), since the heatmap can break at the gap between words.
    """
    from scipy import ndimage

    lab, n = ndimage.label(prob > threshold)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        cells = lab[sl] == i
        if cells.sum() < min_cells:
            continue
        ys, xs = sl
        y0, y1 = ys.start * DET_STRIDE, ys.stop * DET_STRIDE
        if edge is not None:
            y0, y1 = _edges(prob[:, xs].max(axis=1), ys.start, ys.stop, edge)
        box = (xs.start * DET_STRIDE, max(0, y0),
               min(shape[1], xs.stop * DET_STRIDE), min(shape[0], y1))
        out.append((box, float(prob[sl][cells].mean())))
    return merge_boxes(out)


def _edges(profile: NDArray, r0: int, r1: int, level: float) -> tuple[int, int]:
    """Top and bottom picture rows of a region spanning cell rows ``r0:r1``,
    where its row profile crosses ``level`` (between cell centres, linearly).

    A cell is text when its centre is (``train_det.target``), so an edge
    lies between the centres of the last cell in and the first one out,
    not on the outer side of the last cell in.
    """
    s = DET_STRIDE

    def cross(inside: int, outside: int) -> float:
        a = float(profile[inside])
        b = float(profile[outside]) if 0 <= outside < len(profile) else 0.0
        f = 0.5 if a <= b else float(np.clip((a - level) / (a - b), 0.0, 1.0))
        return (inside + 0.5 + f * (outside - inside)) * s

    hot = [r for r in range(r0, r1) if profile[r] >= level] or list(range(r0, r1))
    return int(np.floor(cross(hot[0], hot[0] - 1))), int(np.ceil(cross(hot[-1], hot[-1] + 1)))


BIG_TEXT_MIN_H = 24  # picture rows; half-scale boxes shorter than this are dropped
BIG_TEXT_OVERLAP = 0.3  # most of a half-scale box that may cover a full-scale one


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over the smaller box's area."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def detect_boxes(det: rt.Weights, rgb: NDArray,
                 audio: AudioPlanes | None = None) -> list[tuple[int, int, int, int]]:
    """Text line boxes on ``rgb``, at full scale and, for big text, at half scale.

    Big lettering in heavy noise scores below the threshold at full scale:
    each letter is wider than the detector's view and the noise is
    per-pixel. On a half-scale copy (2 × 2 means) the letters are the
    usual size and the noise is halved. Half-scale boxes at least
    ``BIG_TEXT_MIN_H`` rows tall that don't overlap a full-scale box are
    added. ``audio`` are the picture's audio planes, halved with it.
    """
    h, w = rgb.shape[:2]
    edges = _load(EDGE_FILE)

    def find(img: NDArray, planes: AudioPlanes | None) -> list[tuple[int, int, int, int]]:
        prob = detect_map(det, img, planes)
        found = (boxes_from_map(prob, img.shape[:2], edge=BOX_EDGE) if edges is None
                 else lines_from_maps(prob, edge_maps(edges, img, planes), img.shape[:2]))
        return [b for b, _ in found]

    boxes = find(rgb, audio)
    if h >= 64 and w >= 64:
        hh, hw = h // 2, w // 2
        half = rgb[:hh * 2, :hw * 2].reshape(hh, 2, hw, 2, 3).mean(axis=(1, 3))
        for b in find(np.round(half).astype(np.uint8), audio.half() if audio is not None else None):
            big = (2 * b[0], 2 * b[1], min(w, 2 * b[2]), min(h, 2 * b[3]))
            if big[3] - big[1] < BIG_TEXT_MIN_H:
                continue
            if all(_overlap(big, f) <= BIG_TEXT_OVERLAP for f in boxes):
                boxes.append(big)
    return boxes


# --------------------------------------------------------------------------
# CTC decoding
# --------------------------------------------------------------------------

def greedy(logp: NDArray) -> str:
    """Best path: the most likely class per column, repeats merged and blanks dropped."""
    best = logp.argmax(-1)
    out, prev = [], 0
    for k in best:
        if k != prev and k != 0:
            out.append(CHARSET[k - 1])
        prev = k
    return "".join(out)


def weakest(logp: NDArray) -> float:
    """The lowest top-class probability over the columns where a character wins, 0 if none does.

    A clear reading has every character near 1; one doubtful character
    (B or 8, a smeared digit) pulls this down even when the line as a
    whole is likely, so it gates readings better than the line's average.
    """
    top = logp.max(-1)
    chars = logp.argmax(-1) != 0
    return float(np.exp(top[chars].min())) if chars.any() else 0.0


def _lse(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _add(beams: dict[str, list[float]], p: str, pb: float, pnb: float) -> None:
    e = beams.setdefault(p, [-math.inf, -math.inf])
    e[0], e[1] = _lse(e[0], pb), _lse(e[1], pnb)


def beam_search(logp: NDArray, beam: int = 12, prune: float = -8.0) -> list[tuple[str, float]]:
    """CTC prefix beam search: up to ``beam`` readings with their log-likelihoods, best first."""
    # prefix: (log p ending in a blank, log p ending in a character)
    beams: dict[str, tuple[float, float]] = {"": (0.0, -math.inf)}
    for t in range(logp.shape[0]):
        row = logp[t]
        cand = [k for k in range(1, row.size) if row[k] > prune] or [int(row[1:].argmax()) + 1]
        nxt: dict[str, list[float]] = {}
        for prefix, (pb, pnb) in beams.items():
            tot = _lse(pb, pnb)
            _add(nxt, prefix, tot + float(row[0]), -math.inf)
            last = prefix[-1] if prefix else None
            for k in cand:
                c = CHARSET[k - 1]
                lp = float(row[k])
                if c == last:
                    _add(nxt, prefix, -math.inf, pnb + lp)  # a repeat without a blank collapses
                    _add(nxt, prefix + c, -math.inf, pb + lp)
                else:
                    _add(nxt, prefix + c, -math.inf, tot + lp)
        beams = dict(sorted(((p, (v[0], v[1])) for p, v in nxt.items()),
                            key=lambda kv: -_lse(*kv[1]))[:beam])
    return sorted(((p.strip(), _lse(*v)) for p, v in beams.items()), key=lambda r: -r[1])


def ctc_log_likelihood(logp: NDArray, text: str) -> float:
    """Log-probability that the columns ``logp`` spell ``text`` (CTC forward algorithm)."""
    lab = [CHARSET.index(c) + 1 for c in text if c in CHARSET]
    ext = [0]
    for k in lab:
        ext += [k, 0]
    n, t_len = len(ext), logp.shape[0]
    if t_len == 0:
        return -math.inf
    alpha = np.full(n, -np.inf)
    alpha[0] = logp[0, 0]
    if n > 1:
        alpha[1] = logp[0, ext[1]]
    ext_a = np.array(ext)
    skip = np.zeros(n, bool)  # a step over the blank in between is allowed
    skip[2:] = (ext_a[2:] != 0) & (ext_a[2:] != ext_a[:-2])
    for t in range(1, t_len):
        prev = alpha
        a = prev.copy()
        a[1:] = np.logaddexp(a[1:], prev[:-1])
        a[2:] = np.where(skip[2:], np.logaddexp(a[2:], prev[:-2]), a[2:])
        alpha = a + logp[t, ext_a]
    return float(np.logaddexp(alpha[-1], alpha[-2]) if n > 1 else alpha[-1])


def char_confidence(logp: NDArray, text: str, *, rivals: int = 4,
                    skip_above: float = 0.99) -> tuple[float, ...]:
    """The probability of each character of ``text``, against its likely rivals.

    For each non-space character, the reading is compared with the same
    text where that character is swapped for one of the ``rivals`` classes
    the columns under it rate highest, or dropped: ``p = 1 / (1 + Σ
    exp(ll_rival - ll))``. A character whose own column peak is above
    ``skip_above`` scores that peak without the comparison. Spaces score
    1. Empty when ``text`` cannot be aligned to ``logp``.
    """
    spans = align(logp, text)
    if len(spans) != len(text):
        return ()
    base = ctc_log_likelihood(logp, text)
    out = []
    for i, (ch, (a, b)) in enumerate(zip(text, spans, strict=True)):
        if ch == " ":
            out.append(1.0)
            continue
        k = CHARSET.index(ch) + 1
        cols = logp[a : b + 1]
        peak = float(np.exp(cols[:, k].max()))
        if peak >= skip_above:
            out.append(peak)
            continue
        best = cols.max(axis=0)
        best[[0, k]] = -np.inf
        alts = [CHARSET[j - 1] for j in np.argsort(best)[::-1][:rivals] if best[j] > -np.inf]
        total = 0.0
        for alt in [*alts, ""]:
            variant = text[:i] + alt + text[i + 1 :]
            if not variant.strip():
                continue
            total += math.exp(min(50.0, ctc_log_likelihood(logp, variant) - base))
        out.append(1.0 / (1.0 + total))
    return tuple(out)


def align(logp: NDArray, text: str) -> list[tuple[int, int]]:
    """Where each character of ``text`` sits: its first and last column on
    the most likely CTC path that spells ``text`` (Viterbi). Empty when
    ``text`` is empty or longer than the columns allow."""
    labels = encode_label(text)
    if not labels:
        return []
    ext = [0]
    for k in labels:
        ext += [k, 0]
    t_len, s_len = logp.shape[0], len(ext)
    ext_a = np.array(ext)
    # A label may skip the blank before it unless it repeats the previous one.
    skip = np.zeros(s_len, bool)
    skip[3::2] = ext_a[3::2] != ext_a[1:-2:2]
    score = np.full(s_len, -np.inf)
    score[:2] = logp[0, ext_a[:2]]
    back = np.zeros((t_len, s_len), np.int8)
    for t in range(1, t_len):
        stay = score
        step = np.concatenate([[-np.inf], score[:-1]])
        jump = np.where(skip, np.concatenate([[-np.inf, -np.inf], score[:-2]]), -np.inf)
        cand = np.stack([stay, step, jump])
        back[t] = cand.argmax(0)
        score = cand.max(0) + logp[t, ext_a]
    s = s_len - 1 if score[-1] >= score[-2] else s_len - 2
    if not np.isfinite(score[s]):
        return []
    path = [0] * t_len
    for t in range(t_len - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans: list[list[int]] = [[-1, -1] for _ in labels]
    for t, s in enumerate(path):
        if s % 2:
            i = s // 2
            spans[i][0] = t if spans[i][0] < 0 else spans[i][0]
            spans[i][1] = t
    return [(a, b) for a, b in spans]


def rerank(
    cands: list[tuple[str, float]], weight: float = GRAMMAR_WEIGHT
) -> tuple[str, float, float]:
    """The candidate with the best log-likelihood plus ``weight`` × grammar score per token."""
    best = None
    for text, lp in cands:
        g = callsign.score(text)
        n = max(1, len(text.split()))
        s = lp + weight * g * n
        if best is None or s > best[0]:
            best = (s, text, lp, g)
    if best is None:
        return "", -math.inf, 0.0
    return best[1], best[2], best[3]


# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------

@cache  # every model stays loaded: one read uses them all
def _load(name: str) -> rt.Weights | None:
    path = rt.WEIGHTS_DIR / name
    return rt.load(path) if path.exists() else None


def _recognizers() -> tuple[rt.Weights, ...]:
    return tuple(w for w in (_load(f) for f in REC_FILES) if w is not None)


def load_weights() -> tuple[rt.Weights, tuple[rt.Weights, ...]] | None:
    """The shipped detector and recognizers.

    ``None`` when the detector or every recognizer is missing.
    """
    det, recs = _load(DET_FILE), _recognizers()
    return None if det is None or not recs else (det, recs)


def wants_audio() -> bool:
    """True when the shipped detector or a recognizer takes audio planes (``ml.audio_planes``)."""
    det = _load(DET_FILE)
    return (det is not None and det["d1.weight"].shape[1] > 4) or any(
        w["c1.weight"].shape[1] > 4 for w in _recognizers())


def read_logits(rec: rt.Weights | tuple[rt.Weights, ...], crop: NDArray) -> NDArray[np.float32]:
    """``recognize_logits`` of one recognizer, or of several with their probabilities averaged."""
    if isinstance(rec, rt.Weights):
        return recognize_logits(rec, crop)
    lps = [recognize_logits(w, crop) for w in rec]
    if len(lps) == 1:
        return lps[0]
    return (np.logaddexp.reduce(np.stack(lps), axis=0) - math.log(len(lps))).astype(np.float32)


def _edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def apply_ids(logp: NDArray, text: str, log_prob: float, calls: Sequence[str],
              margin: float = ID_MARGIN) -> tuple[str, float, str | None]:
    """Let station-ID callsigns correct a reading, where the pixels allow it.

    A word of ``text`` within ``ID_EDITS`` edits of one of ``calls`` is
    replaced by that call when the line's CTC likelihood of the result
    (``ctc_log_likelihood``) is no more than ``margin`` nats below the
    reading's: the picture must support the call, so an ID cannot write
    text that is not there. A word equal to a call confirms it unchanged.
    Returns the text, its log-likelihood, and the call matched (or
    ``None``).
    """
    words = text.split()
    norm = [callsign.normalize(c) for c in calls]
    best: tuple[float, str, str] | None = None
    for i, w in enumerate(words):
        for c in norm:
            if w == c:
                return text, log_prob, c
            if _edits(w, c) > ID_EDITS or abs(len(w) - len(c)) > 1:
                continue
            alt = " ".join(words[:i] + [c] + words[i + 1 :])
            lp = ctc_log_likelihood(logp, alt)
            if lp >= log_prob - margin and (best is None or lp > best[0]):
                best = (lp, alt, c)
    if best is None:
        return text, log_prob, None
    return best[1], best[0], best[2]


def apply_priors(logp: NDArray, text: str, log_prob: float, chars: Sequence[float],
                 calls: Sequence[str], fixers: Sequence[str] = (), margin: float = PRIOR_MARGIN
                 ) -> tuple[str, float, str | None]:
    """Match a reading against callsigns it may well show.

    A word of ``text`` equal to one of ``calls`` or ``fixers`` is matched
    as it is. A word one substitution from one of ``fixers`` is replaced by
    it when the reader was unsure of that character (``chars`` below
    ``SURE_CHAR``) and the line's CTC likelihood of the result is no more
    than ``margin`` nats below the reading's. Only a few current calls
    should fix: in a log full of calls a character apart, fixing turned
    right reads into wrong ones (training/textnet/prior_study.py).
    Returns the text, its log-likelihood, and the call matched (or ``None``).
    """
    words = text.split(" ")
    fix = {callsign.normalize(c) for c in fixers}
    match = {callsign.normalize(c) for c in calls} | fix
    best: tuple[float, str, str] | None = None
    pos = 0
    for i, w in enumerate(words):
        if w in match:
            return text, log_prob, w
        for k, ch in enumerate(w):
            if len(chars) != len(text) or chars[pos + k] >= SURE_CHAR:
                continue
            for c in CHARSET[1:]:
                if c == ch:
                    continue
                alt_w = w[:k] + c + w[k + 1:]
                if alt_w not in fix:
                    continue
                alt = " ".join(words[:i] + [alt_w] + words[i + 1:])
                lp = ctc_log_likelihood(logp, alt)
                if lp >= log_prob - margin and (best is None or lp > best[0]):
                    best = (lp, alt, alt_w)
        pos += len(w) + 1
    if best is None:
        return text, log_prob, None
    return best[1], best[0], best[2]


def read_line(rgb: NDArray, box: tuple[int, int, int, int],
              rec: rt.Weights | tuple[rt.Weights, ...] | None = None, *,
              beam: int = 12, known_calls: Sequence[str] = (),
              likely_calls: Sequence[str] = (), recent_calls: Sequence[str] = (),
              audio: AudioPlanes | None = None) -> TextRead | None:
    """Read the text in ``box``; ``None`` without recognizer weights.

    ``audio`` are the picture's audio planes (``ml.audio_planes``), when
    it was decoded from audio here. ``known_calls`` are callsigns from the station's FSK or CW ID; a
    reading close to one is checked against it (``apply_ids``).
    ``likely_calls`` (the log) and ``recent_calls`` (the user's own,
    stations heard lately) are callsigns the picture may well show: a
    recent one may fix an unsure character, and either vouches for its
    call when the line reads as it at ``PRIOR_CONFIDENT`` or better
    (``apply_priors``).
    """
    rec = rec or _recognizers()
    if not rec:
        return None
    logp = read_logits(rec, crop_line(rgb, box, audio))
    text, lp, g = rerank(beam_search(logp, beam=beam))
    match = None
    if known_calls and text:
        text, lp, match = apply_ids(logp, text, lp, known_calls)
        g = callsign.score(text)
    n = max(1, len(text))
    if match is not None and math.exp(lp / n) < CONFIDENT and text != match:
        # The ID vouches for its call, not for the rest of a doubtful line
        # (a house beside a call read as "CQ"): keep the call alone.
        narrow = _call_box(rgb, box, logp, text, match)
        if narrow is not None:
            logp = read_logits(rec, crop_line(rgb, narrow, audio))
            lp = ctc_log_likelihood(logp, match)
            # The station ID vouches for every character of its call.
            return TextRead(match, narrow, float(math.exp(lp / len(match))), float(lp),
                            float(callsign.score(match)), weakest(logp), match,
                            (1.0,) * len(match))
    chars = char_confidence(logp, text) if text else ()
    if match is not None and chars:
        chars = _vouch(text, chars, match)
    prior = None
    if match is None and (likely_calls or recent_calls) and text:
        alt, alt_lp, prior = apply_priors(logp, text, lp, chars, likely_calls, recent_calls)
        if prior is not None and math.exp(alt_lp / len(alt)) >= PRIOR_CONFIDENT:
            text, lp, n = alt, alt_lp, len(alt)
            g = callsign.score(text)
            if math.exp(lp / n) < CONFIDENT and text != prior:
                # Vouch for the call, not for the rest of a doubtful line.
                narrow = _call_box(rgb, box, logp, text, prior)
                if narrow is not None:
                    nlogp = read_logits(rec, crop_line(rgb, narrow, audio))
                    nlp = ctc_log_likelihood(nlogp, prior)
                    return TextRead(prior, narrow, float(math.exp(nlp / len(prior))), float(nlp),
                                    float(callsign.score(prior)), weakest(nlogp), None,
                                    (1.0,) * len(prior), prior)
            chars = _vouch(text, char_confidence(logp, text), prior)
        else:
            prior = None
    return TextRead(text, tuple(int(v) for v in box), float(math.exp(lp / n)), float(lp), float(g),
                    weakest(logp), match, chars, prior)


#: Trim these fractions of the box height from the top or bottom to exclude
#: shadows or underlines. Widen each box by REREAD_WIDEN times its height
#: on each side to include clipped letters.
REREAD_TRIMS = (0.25, 0.33)
REREAD_WIDEN = 0.3
#: Minimum box height in pixels for a second pass.
REREAD_MIN_H = 12
#: Confidence threshold for the best result from the extra boxes: the best of
#: ten reads is luckier than one, so it needs more than ``CONFIDENT``.
REREAD_CONFIDENT = 0.98


def reread_boxes(box: tuple[int, int, int, int], shape: tuple[int, ...]
                 ) -> list[tuple[int, int, int, int]]:
    """Return alternate crops of ``box`` within the image width given by ``shape``.

    Return four trimmed boxes and wider versions of all five boxes, including
    the original. Return an empty list for heights below ``REREAD_MIN_H``.
    """
    x0, y0, x1, y1 = box
    h = y1 - y0
    if h < REREAD_MIN_H:
        return []
    out = []
    for f in REREAD_TRIMS:
        d = round(f * h)
        out += [(x0, y0 + d, x1, y1), (x0, y0, x1, y1 - d)]
    width = shape[1]
    for b in [*out, box]:
        d = round(REREAD_WIDEN * (b[3] - b[1]))
        out.append((max(0, b[0] - d), b[1], min(width, b[2] + d), b[3]))
    return out


def read_box(rgb: NDArray, box: tuple[int, int, int, int],
             rec: rt.Weights | tuple[rt.Weights, ...] | None = None, **kw) -> TextRead | None:
    """Return the highest-scoring read and its box, or None if the first read fails.

    For a low-confidence result with at least ``MIN_CONFIDENT_CHARS`` non-space
    characters, try the crops from ``reread_boxes``. If a replacement scores
    below ``REREAD_CONFIDENT``, cap its confidence below ``CONFIDENT``.
    """
    first = read_line(rgb, box, rec, **kw)
    if first is None or first.confident or (
            len(first.text.replace(" ", "")) < MIN_CONFIDENT_CHARS):
        return first
    best = first
    for b in reread_boxes(box, rgb.shape):
        r = read_line(rgb, b, rec, **kw)
        if r is not None and r.confidence > best.confidence:
            best = r
    if best is not first and CONFIDENT <= best.confidence < REREAD_CONFIDENT:
        best = replace(best, confidence=0.99 * CONFIDENT)
    return best


def line_probability(rgb: NDArray, read: TextRead,
                     rec: rt.Weights | tuple[rt.Weights, ...], audio: AudioPlanes) -> float:
    """The probability that ``read`` is right, from two more reads of its box.

    One sees only the audio planes and the other only the picture. Noise
    that turns one letter into another in the picture seldom does the same
    in the audio planes, so agreement counts as well as confidence.
    """
    found = line_evidence(rgb, read, rec, audio)
    score = sum(w * f for w, f in zip(LINE_WEIGHTS, found, strict=True))
    return 1.0 / (1.0 + math.exp(-score))


def line_evidence(rgb: NDArray, read: TextRead, rec: rt.Weights | tuple[rt.Weights, ...],
                  audio: AudioPlanes) -> list[float]:
    """What ``line_probability`` weighs, in the order of ``LINE_WEIGHTS``."""
    def bare(text: str) -> str:
        return callsign.normalize(text).replace(" ", "")

    def logit(p: float) -> float:
        p = min(max(p, 0.01), 0.995)
        return math.log(p / (1.0 - p))

    text = bare(read.text)
    crop = crop_line(rgb, read.box, audio)
    found = [logit(read.confidence)]
    for hidden in (slice(0, 4), slice(4, None)):  # the picture's planes, then the audio's
        x = crop.copy()
        x[hidden] = 0.0
        got, lp, _ = rerank(beam_search(read_logits(rec, x)))
        other = bare(got)
        alike = 1.0 - _edits(text, other) / max(len(text), len(other), 1)
        agrees = float(other == text)
        found += [agrees * logit(math.exp(lp / max(1, len(got)))), alike, agrees]
    return [*found, min(len(text), 12) / 12.0, 1.0]


def _takes_audio(rec: rt.Weights | tuple[rt.Weights, ...]) -> bool:
    recs = (rec,) if isinstance(rec, rt.Weights) else rec
    return all(w["c1.weight"].shape[1] == REC_IN_AUDIO for w in recs)


def _vouch(text: str, chars: tuple[float, ...], call: str) -> tuple[float, ...]:
    """``chars`` with the word ``call`` of ``text`` set sure: a station ID read it."""
    out, pos = list(chars), 0
    for w in text.split(" "):
        if w == call:
            out[pos : pos + len(w)] = [1.0] * len(w)
        pos += len(w) + 1
    return tuple(out)


def _call_box(rgb: NDArray, box: tuple[int, int, int, int], logp: NDArray, text: str,
              call: str) -> tuple[int, int, int, int] | None:
    """The part of ``box`` holding the word ``call`` of the reading ``text``."""
    words = text.split()
    if call not in words:
        return None
    first = sum(len(w) + 1 for w in words[: words.index(call)])
    spans = align(logp, text)
    if len(spans) != len(text):
        return None
    a, b = spans[first][0], spans[first + len(call) - 1][1]
    # The crop's columns, back to picture pixels (as crop_line pads).
    h_img, w_img = rgb.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    p = max(1, round(0.25 * max(1, y1 - y0)))
    px0, px1 = max(0, x0 - p), min(w_img, x1 + p)
    per_col = (px1 - px0) / logp.shape[0]
    char_w = (b - a + 1) * per_col / len(call)
    nx0 = max(x0, int(px0 + a * per_col - char_w / 2))
    nx1 = min(x1, int(math.ceil(px0 + (b + 1) * per_col + char_w / 2)))
    return (nx0, y0, nx1, y1) if nx1 > nx0 else None


def read_text(rgb: NDArray,
              weights: tuple[rt.Weights, rt.Weights | tuple[rt.Weights, ...]] | None = None,
              *, min_confidence: float = 0.0, min_weakest: float = 0.0,
              known_calls: Sequence[str] = (), likely_calls: Sequence[str] = (),
              recent_calls: Sequence[str] = (), audio: AudioPlanes | None = None,
              stacked: bool = True, reread: bool = True) -> list[TextRead]:
    """Find and read every text line on ``rgb`` (``(H, W, 3)`` uint8), top to bottom.

    ``audio`` are the picture's audio planes, passed to ``read_line``. With
    them, each likely line is read twice more to judge whether it is right
    (``line_probability``).

    Readings below ``min_confidence`` (the per-character geometric mean) or
    ``min_weakest`` (the doubtful-character score, ``TextRead.weakest``)
    are dropped. ``known_calls`` are callsigns from the sender's station
    ID (``core.station_id``); ``likely_calls`` (the log) and
    ``recent_calls`` (the user's own, stations heard lately) callsigns the
    picture may well show. All are passed to ``read_line``. Return an empty
    list when the weights are not shipped.

    Set ``reread`` to False to skip alternate crops for low-confidence lines.
    Each additional crop takes about 16 ms to read.

    If ``stacked`` is true and the models are installed, include columns of
    upright letters. Omit lines with at least half their area in one column.
    """
    weights = weights or load_weights()
    if weights is None:
        return []
    det, rec = weights
    rgb = np.asarray(rgb)
    judge = audio is not None and _takes_audio(rec)
    out = []
    for box in detect_boxes(det, rgb, audio):
        read = read_box if reread else read_line
        r = read(rgb, box, rec, known_calls=known_calls, likely_calls=likely_calls,
                 recent_calls=recent_calls, audio=audio)
        if r is None or not r.text:
            continue
        if (judge and r.confidence >= SECOND_READ_MIN and r.id_match is None
                and r.prior_match is None
                and len(r.text.replace(" ", "")) >= MIN_CONFIDENT_CHARS):
            r = replace(r, right=line_probability(rgb, r, rec, audio))  # type: ignore[arg-type]
        out.append(r)
    if stacked:
        from open_sstv.ml.stacked import read_stacked

        cols = read_stacked(rgb, known_calls=known_calls, likely_calls=likely_calls,
                            recent_calls=recent_calls)
        out = with_stacked(out, cols)
    out = [r for r in out if r.confidence >= min_confidence and r.weakest >= min_weakest]
    return sorted(out, key=lambda r: (r.box[1], r.box[0]))


#: Minimum fraction of a line box covered by one column to discard the line.
STACK_COVER = 0.5


def with_stacked(lines: list[TextRead], columns: list[TextRead]) -> list[TextRead]:
    """Combine horizontal ``lines`` and stacked ``columns`` from one image.

    Return the lines followed by the columns. Exclude any line with at least
    ``STACK_COVER`` of its area inside a single column.
    """
    kept = [r for r in lines if not any(_inside(r.box, c.box) >= STACK_COVER for c in columns)]
    return kept + columns


def _inside(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Return the fraction of box ``a`` covered by ``b``, or zero for zero area."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return 0.0 if w <= 0 or h <= 0 or area <= 0 else w * h / area


def legibility(reads: list[TextRead]) -> float:
    """How well a picture's text reads: summed log-likelihood plus grammar, per character.

    Higher is better. Meant for ranking candidate decodes of the same
    transmission, which share their text; 0 when nothing was read.
    """
    n = sum(len(r.text) for r in reads)
    if n == 0:
        return 0.0
    total = sum(r.log_prob + GRAMMAR_WEIGHT * r.grammar * max(1, len(r.text.split()))
                for r in reads)
    return total / n


__all__ = [
    "CHARSET", "CONFIDENT", "CONFIDENT_LINE", "MIN_CONFIDENT_CHARS", "CROP_H", "ID_EDITS",
    "ID_MARGIN", "N_CLASSES",
    "PRIOR_CONFIDENT", "PRIOR_MARGIN", "SHOW_SHARE", "SURE_CHAR", "char_confidence",
    "TextRead", "align", "apply_ids", "apply_priors", "beam_search", "boxes_from_map",
    "crop_line", "fit_crop",
    "wants_audio",
    "ctc_log_likelihood", "detect_map",
    "encode_label", "greedy", "label_ok", "legibility", "line_probability",
    "load_weights", "merge_boxes", "read_line",
    "read_logits", "read_text", "recognize_logits", "rerank", "weakest", "with_stacked",
]
