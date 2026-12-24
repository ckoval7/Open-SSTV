"""Text-line patches from ``make_data`` output, for the recognizer and detector.

``patches(dirs)`` cuts each labelled line out of its decoded picture with
a margin, so training can jitter the box without reopening the PNG. The
result is cached next to the data (``rec_lines.bin`` and its index
``rec_lines.npz``) and read from disk as needed: large sets don't fit in
memory. Where ``make_data --audio`` wrote the audio planes
(``<seed>.aud.npz``), each patch has its own in ``audio``
(``AudioPlanes.to_bytes`` form, else ``None``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from open_sstv.ml import textnet as tn

MARGIN = 0.6  # of the box height, kept around each patch for jitter
SNAP_P = 0.5  # share of training boxes snapped out to the detector's cell grid
MIN_NCC = 0.4  # decodes aligned worse than this are failures, not hard examples


SKIPPED = str.maketrans("", "", "!?,;'\"()&+=#@*%")  # drawn but not in the set: the reader learns to skip them


def _readable(text: str) -> bool:
    """True when the characters of ``text`` are in the set or ones the reader skips."""
    left = text.translate(SKIPPED)
    return bool(left.strip()) and tn.label_ok(left)


def _samples(d: Path):
    for j in sorted(d.glob("*.json")):
        info = json.loads(j.read_text())
        if info.get("ncc", -1) < MIN_NCC or not (d / f"{j.stem}.png").exists():
            continue
        yield j.stem, info


class _OnDisk:
    """Arrays in one file, mapped on first use in each process. ``get(ref)``
    takes the (offset, shape, dtype) that ``put`` returned."""

    def __init__(self, path: Path) -> None:
        self.path, self._map = path, None

    def __getstate__(self):
        return {"path": self.path, "_map": None}

    def get(self, ref) -> np.ndarray:
        if self._map is None:
            self._map = np.memmap(self.path, np.uint8, "r")
        off, shape, dtype = ref
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.asarray(self._map[off:off + n]).view(dtype).reshape(shape)


def _put(f, a: np.ndarray):
    f.write(b"\0" * (-f.tell() % 16))
    ref = (f.tell(), a.shape, a.dtype.str)
    f.write(np.ascontiguousarray(a).tobytes())
    return ref


def _extract(d: Path, f) -> dict:
    """Write the patches and audio planes of ``d`` to the open file ``f``; return the index."""
    texts, patches, boxes, snr, seeds, audio = [], [], [], [], [], []
    for stem, info in _samples(d):
        items = [(k, t) for k, t in enumerate(info["text"]) if _readable(t["text"])]
        if not items:
            continue
        img = np.asarray(Image.open(d / f"{stem}.png").convert("RGB"))
        aud_path = d / f"{stem}.aud.npz"
        aud = np.load(aud_path) if aud_path.exists() else None
        top, bottom = info["rows"]
        for k, t in items:
            x0, y0, x1, y1 = t["box"]
            if y0 < top or y1 > bottom or y1 - y0 < 4 or x1 - x0 < 4:
                continue
            m = int(np.ceil(MARGIN * (y1 - y0)))
            px0, py0 = max(0, x0 - m), max(0, y0 - m)
            px1, py1 = min(img.shape[1], x1 + m), min(img.shape[0], y1 + m)
            patches.append(_put(f, img[py0:py1, px0:px1]))
            boxes.append((x0 - px0, y0 - py0, x1 - px0, y1 - py0))
            texts.append(t["text"])
            snr.append(info["snr_db"])
            seeds.append(int(stem))
            # Kept quantised (``AudioPlanes.to_bytes``): a quarter of the memory.
            audio.append(None if aud is None else
                         {"hi": _put(f, aud[f"hi{k}"]), "lo": _put(f, aud[f"lo{k}"]), "ycc": aud["ycc"]})
    return {"texts": texts, "patches": patches, "boxes": boxes, "snr": snr, "seeds": seeds, "audio": audio}


class _Lazy:
    """The ``patches`` or ``audio`` column of a line set, read when indexed."""

    def __init__(self) -> None:
        self.refs: list = []

    def add(self, disk: _OnDisk, refs: list) -> None:
        self.refs += [(disk, r) for r in refs]

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, i):
        disk, r = self.refs[i]
        if isinstance(r, dict):
            return {"hi": disk.get(r["hi"]), "lo": disk.get(r["lo"]), "ycc": r["ycc"]}
        return None if r is None else disk.get(r)

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def patches(dirs: list[str | Path]) -> dict:
    """Every labelled line in ``dirs``: ``texts``, ``patches`` (uint8), ``boxes`` (in the patch), ``snr``."""
    out: dict = {"texts": [], "patches": _Lazy(), "boxes": [], "snr": [], "seeds": [], "audio": _Lazy()}
    for d in (Path(x).expanduser() for x in dirs):
        index, lines = d / "rec_lines.npz", d / "rec_lines.bin"
        n_json = len(list(d.glob("*.json")))
        part = None
        if index.exists():
            z = np.load(index, allow_pickle=True)
            if int(z["n_json"]) == n_json:
                part = z["part"].item()
        if part is None:
            with open(lines, "wb") as f:
                part = _extract(d, f)
            np.savez(index, part=np.array(part, dtype=object), n_json=n_json)
        for k in out:
            if isinstance(out[k], _Lazy):
                out[k].add(_OnDisk(lines), part[k])
            else:
                out[k] += list(part[k])
    return out


def stack_strips(dirs: list[str | Path], copies: int = 3, seed: int = 0) -> dict:
    """Build horizontal strips from stacked letters in sample directories ``dirs``.

    Return a ``patches`` dictionary with spaces removed from labels. The first
    of ``copies`` strips uses the original boxes. For later copies, ``seed``
    sets the random shifts of the box edges. Each directory has a
    ``stack_cache.npz`` cache keyed by sample count and ``copies``.
    """
    from open_sstv.ml import stacked as st

    out: dict = {"texts": [], "patches": [], "boxes": [], "snr": [], "seeds": [], "audio": []}
    for d in (Path(x).expanduser() for x in dirs):
        cache = d / "stack_cache.npz"
        n_json = len(list(d.glob("*.json")))
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            if int(z["n_json"]) == n_json and int(z["copies"]) == copies:
                part = z["part"].item()
                for k in out:
                    out[k] += list(part[k])
                continue
        rng = np.random.default_rng(seed)
        part = {k: [] for k in out}
        for stem, info in _samples(d):
            items = [t for t in info["text"] if t.get("letters")]
            if not items:
                continue
            img = np.asarray(Image.open(d / f"{stem}.png").convert("RGB"))
            top, bottom = info["rows"]
            for t in items:
                if t["box"][1] < top or t["box"][3] > bottom:
                    continue
                label = t["text"].replace(" ", "")
                if not tn.label_ok(label):
                    continue
                for c in range(copies):
                    col = []
                    for x0, y0, x1, y1 in t["letters"]:
                        h = y1 - y0
                        if c:
                            x0, x1 = x0 + rng.normal(0, 0.08) * h, x1 + rng.normal(0, 0.08) * h
                            y0, y1 = y0 + rng.normal(0, 0.06) * h, y1 + rng.normal(0, 0.06) * h
                        b = (max(0, int(round(x0))), max(0, int(round(y0))),
                             int(round(max(x1, x0 + 2))), int(round(max(y1, y0 + 2))))
                        col.append((b, 1.0))
                    s, inner = st.strip(img, col)
                    part["patches"].append(s)
                    part["boxes"].append(inner)
                    part["texts"].append(label)
                    part["snr"].append(info["snr_db"])
                    part["seeds"].append(int(stem))
                    part["audio"].append(None)
        np.savez(cache, part=np.array(part, dtype=object), n_json=n_json, copies=copies)
        for k in out:
            out[k] += list(part[k])
    return out


def column_crops(dirs: list[str | Path]) -> dict:
    """Extract whole columns from sample directories ``dirs``.

    Return a ``patches`` dictionary with each crop rotated anticlockwise to put
    the top letter on the left. Labels omit spaces. Each directory has a
    ``column_cache.npz`` cache keyed by sample count.
    """
    out: dict = {"texts": [], "patches": [], "boxes": [], "snr": [], "seeds": [], "audio": []}
    for d in (Path(x).expanduser() for x in dirs):
        cache = d / "column_cache.npz"
        n_json = len(list(d.glob("*.json")))
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            if int(z["n_json"]) == n_json:
                part = z["part"].item()
                for k in out:
                    out[k] += list(part[k])
                continue
        part = {k: [] for k in out}
        for stem, info in _samples(d):
            items = [t for t in info["text"] if t.get("letters")]
            if not items:
                continue
            img = np.asarray(Image.open(d / f"{stem}.png").convert("RGB"))
            top, bottom = info["rows"]
            for t in items:
                x0, y0, x1, y1 = t["box"]
                label = t["text"].replace(" ", "")
                if y0 < top or y1 > bottom or not tn.label_ok(label):
                    continue
                m = int(np.ceil(MARGIN * (x1 - x0)))
                px0, py0 = max(0, x0 - m), max(0, y0 - m)
                px1, py1 = min(img.shape[1], x1 + m), min(img.shape[0], y1 + m)
                patch = np.rot90(img[py0:py1, px0:px1]).copy()
                # Rotation maps patch coordinates (x, y) to (y, width - 1 - x).
                pw = px1 - px0
                part["patches"].append(patch)
                part["boxes"].append((y0 - py0, pw - (x1 - px0), y1 - py0, pw - (x0 - px0)))
                part["texts"].append(label)
                part["snr"].append(info["snr_db"])
                part["seeds"].append(int(stem))
                part["audio"].append(None)
        np.savez(cache, part=np.array(part, dtype=object), n_json=n_json)
        for k in out:
            out[k] += list(part[k])
    return out


def jitter_crop(patch: np.ndarray, box, rng: np.random.Generator | None, audio=None,
                errors: np.ndarray | None = None) -> np.ndarray:
    """Prepare a line for recognition with optional random changes to its box.

    ``patch`` is an RGB array. ``box`` gives (left, top, right, bottom) in patch
    pixels. ``audio`` supplies optional audio planes aligned with the patch.
    Pass a NumPy generator as ``rng`` for training or None to disable random changes.
    With ``errors``, each training crop has a 75% chance of using a random row
    of this (N, 4) array of offsets in box order, measured in line heights.

    Return a float32 array of shape ``(C, CROP_H, W)`` with RGB, luma, and any
    audio channels and mode flags.

    Raises:
        ValueError: If sampling from an empty error array.
    """
    x0, y0, x1, y1 = box
    if rng is not None and errors is not None and rng.random() < 0.75:
        h = y1 - y0
        e = errors[rng.integers(len(errors))] * h
        x0, y0, x1, y1 = x0 + e[0], y0 + e[1], x1 + e[2], y1 + e[3]
        if rng.random() < 0.3:
            s = rng.uniform(0.85, 1.15)
            y0, y1 = (y0 + y1) / 2 - (y1 - y0) * s / 2, (y0 + y1) / 2 + (y1 - y0) * s / 2
        rng = None
    if rng is not None:
        h = y1 - y0
        x0 += rng.normal(0, 0.15) * h
        x1 += rng.normal(0, 0.15) * h
        y0 += rng.normal(0, 0.08) * h
        y1 += rng.normal(0, 0.08) * h
        if rng.random() < 0.3:  # stretch, as tall or narrow fonts do
            s = rng.uniform(0.75, 1.3)
            cx = (x0 + x1) / 2
            x0, x1 = cx - (cx - x0) * s, cx + (x1 - cx) * s
        if rng.random() < SNAP_P:  # out to the detector's cell grid, as its boxes come
            g = tn.DET_STRIDE
            ox, oy = rng.integers(0, g, 2)
            x0, y0 = np.floor((x0 - ox) / g) * g + ox, np.floor((y0 - oy) / g) * g + oy
            x1, y1 = np.ceil((x1 - ox) / g) * g + ox, np.ceil((y1 - oy) / g) * g + oy
            if rng.random() < 0.3:  # a map a cell too tall
                y0, y1 = (y0 - g, y1) if rng.random() < 0.5 else (y0, y1 + g)
    box = (int(round(x0)), int(round(y0)), int(round(max(x1, x0 + 4))), int(round(max(y1, y0 + 4))))
    return tn.crop_line(patch, box, audio)
