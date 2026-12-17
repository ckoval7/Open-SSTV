"""Index the on-air recordings and pair them with meme_sources decodes.

Writes ``$OPEN_SSTV_DATA/derived/onair_index.json``, one entry per WAV with
what ``deep_search`` finds in it, and ``$OPEN_SSTV_DATA/derived/pairs.json``,
one entry per meme_sources received PNG with its WAV.

A received PNG's WAV is the nearest ``test`` recording of the same mode within
30 s. The match is verified by comparing the PNG with the image that
``deep_search`` decodes from the WAV (no denoising, so it is close to what the
live decoder showed).

    python -m training.data.build_pairs [--jobs 24]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from training.common import DERIVED, MEMES, ONAIR, parse_name, read_wav


def _scan(wav: str) -> dict:
    from open_sstv.core.deep_search import deep_search

    x, fs = read_wav(wav)
    imgs = deep_search(x, fs, denoise=False)
    t, mode, build = parse_name(wav)
    out = {
        "wav": Path(wav).name,
        "time": t.isoformat(),
        "mode_tag": mode,
        "build": build,
        "fs": fs,
        "seconds": round(x.size / fs, 2),
        "images": [],
    }
    for im in imgs:
        out["images"].append({
            "mode": im.mode.name.lower(),
            "source": im.source,
            "start_s": round(im.start_s, 3),
            "first_row": im.first_row,
            "lines": im.lines,
            "complete": im.complete,
            "offset_hz": round(float(im.offset_hz), 1),
            "snr_db": None if not np.isfinite(im.snr_db) else round(float(im.snr_db), 1),
        })
    # Save the decodes for verification and later comparison.
    dec_dir = DERIVED / "onair_decodes"
    dec_dir.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(imgs):
        im.image.convert("RGB").save(dec_dir / f"{Path(wav).stem}__{i}.png")
    return out


def _luma(path: Path) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(np.asarray(Image.open(path).convert("L"), np.float64), 2.0)


def shifted_ncc(a: np.ndarray, b: np.ndarray, max_dy: int = 40, max_dx: int = 12) -> tuple[float, int, int]:
    """Best NCC of smoothed luma over small shifts, on rows both images have."""
    best = (-1.0, 0, 0)
    h, w = a.shape
    for dy in range(-max_dy, max_dy + 1, 2):
        for dx in range(-max_dx, max_dx + 1, 2):
            ya, yb = max(0, dy), max(0, -dy)
            xa, xb = max(0, dx), max(0, -dx)
            A = a[ya:h - yb, xa:w - xb]
            B = b[yb:h - ya, xb:w - xa]
            m = (A.std(axis=1) > 2) & (B.std(axis=1) > 2)   # skip blank rows
            if m.sum() < 16:
                continue
            A, B = A[m] - A[m].mean(), B[m] - B[m].mean()
            v = float((A * B).sum() / (np.sqrt((A * A).sum() * (B * B).sum()) + 1e-9))
            if v > best[0]:
                best = (v, dy, dx)
    return best


def _best_match(png: Path, wav_entry: dict) -> tuple[int | None, float, int, int]:
    """Index of the WAV image most like ``png``, its NCC and (dy, dx)."""
    ref = _luma(png)
    best, best_v = (None, -1.0, 0, 0), -1.0
    for i, _ in enumerate(wav_entry["images"]):
        p = DERIVED / "onair_decodes" / f"{Path(wav_entry['wav']).stem}__{i}.png"
        dec = _luma(p)
        if dec.shape != ref.shape:
            continue
        v, dy, dx = shifted_ncc(dec, ref)
        if v > best_v:
            best, best_v = (i, v, dy, dx), v
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--reuse-index", action="store_true", help="skip the WAV scan")
    a = ap.parse_args()
    DERIVED.mkdir(parents=True, exist_ok=True)

    if a.reuse_index:
        index = json.loads((DERIVED / "onair_index.json").read_text())
    else:
        wavs = sorted(str(p) for p in ONAIR.glob("*.wav"))
        with ProcessPoolExecutor(a.jobs) as ex:
            index = list(ex.map(_scan, wavs))
        (DERIVED / "onair_index.json").write_text(json.dumps(index, indent=1))
    by_name = {e["wav"]: e for e in index}

    pairs = []
    for png in sorted(MEMES.glob("*/received/*.png")):
        t, mode, build = parse_name(png)
        cands = [
            e for e in index
            if e["mode_tag"] == mode and e["build"] == "test"
            and abs((parse_name(e["wav"])[0] - t).total_seconds()) <= 30
        ]
        cands.sort(key=lambda e: abs((parse_name(e["wav"])[0] - t).total_seconds()))
        entry = {
            "folder": png.parent.parent.name,
            "received": str(png.relative_to(MEMES)),
            "mode": mode,
            "build": build,
            "wav": None,
        }
        if cands:
            e = by_name[cands[0]["wav"]]
            i, v, dy, dx = _best_match(png, e)
            entry.update({
                "wav": e["wav"],
                "dt_s": (parse_name(e["wav"])[0] - t).total_seconds(),
                "image_index": i,
                "verify_ncc": None if i is None else round(v, 3),
                "shift": [dy, dx],
                # A WAV with no image of its own (live start lost the VIS and
                # deep_search found no sync) is still the right recording.
                "verified": None if i is None else v >= 0.6,
            })
        pairs.append(entry)
    (DERIVED / "pairs.json").write_text(json.dumps(pairs, indent=1))

    for e in pairs:
        print(f"{e['folder']:34s} {e['build']:14s} {e.get('wav') or '-':40s} "
              f"img={e.get('image_index')} ncc={e.get('verify_ncc')} shift={e.get('shift')}")
    n_img = sum(len(e["images"]) for e in index)
    print(f"{len(index)} WAVs, {n_img} images found, "
          f"{sum(1 for e in index if not e['images'])} WAVs with none")


if __name__ == "__main__":
    main()
