"""Text-line patches from ``make_data`` output, for the recognizer and detector.

``patches(dirs)`` cuts each labelled line out of its decoded picture with
a margin, so training can jitter the box without reopening the PNG. The
result is cached next to the data (``rec_cache.npz``). Where ``make_data
--audio`` wrote the audio planes (``<seed>.aud.npz``), each patch has its
own in ``audio`` (``AudioPlanes.to_bytes`` form, else ``None``).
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


def _samples(d: Path):
    for j in sorted(d.glob("*.json")):
        info = json.loads(j.read_text())
        if info.get("ncc", -1) < MIN_NCC or not (d / f"{j.stem}.png").exists():
            continue
        yield j.stem, info


def _extract(d: Path) -> dict:
    texts, patches, boxes, snr, seeds, audio = [], [], [], [], [], []
    for stem, info in _samples(d):
        items = [(k, t) for k, t in enumerate(info["text"]) if tn.label_ok(t["text"]) and t["text"].strip()]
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
            patches.append(img[py0:py1, px0:px1].copy())
            boxes.append((x0 - px0, y0 - py0, x1 - px0, y1 - py0))
            texts.append(t["text"])
            snr.append(info["snr_db"])
            seeds.append(int(stem))
            # Kept quantised (``AudioPlanes.to_bytes``): a quarter of the memory.
            audio.append(None if aud is None else
                         {"hi": aud[f"hi{k}"], "lo": aud[f"lo{k}"], "ycc": aud["ycc"]})
    return {"texts": texts, "patches": patches, "boxes": boxes, "snr": snr, "seeds": seeds, "audio": audio}


def patches(dirs: list[str | Path]) -> dict:
    """Every labelled line in ``dirs``: ``texts``, ``patches`` (uint8), ``boxes`` (in the patch), ``snr``."""
    out: dict = {"texts": [], "patches": [], "boxes": [], "snr": [], "seeds": [], "audio": []}
    for d in (Path(x).expanduser() for x in dirs):
        cache = d / "rec_cache.npz"
        n_json = len(list(d.glob("*.json")))
        part = None
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            if int(z["n_json"]) == n_json and "audio" in z["part"].item():
                part = z["part"].item()
        if part is None:
            part = _extract(d)
            np.savez(cache, part=np.array(part, dtype=object), n_json=n_json)
        for k in out:
            out[k] += list(part[k])
    return out


def jitter_crop(patch: np.ndarray, box, rng: np.random.Generator | None, audio=None) -> np.ndarray:
    """``tn.crop_line`` of ``box`` in ``patch`` (and its ``audio``), with the box moved and resized at random."""
    x0, y0, x1, y1 = box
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
