"""Build TextNet training examples: decoded pictures with their text boxes.

Each example is one generated transmission decoded the way Decode Audio
decodes it (``deep_search`` with the denoiser and the LineNet steer), then
aligned to the clean picture so the generator's text boxes fit it. Written
per seed:

- ``<seed>.png``: the decoded picture in clean-picture coordinates (rows
  the decode didn't reach are black);
- ``<seed>.json``: the text items (string and glyph box), the vertical
  shift and NCC of the alignment, the rows covered, mode and SNR.

    python -m training.textnet.make_data OUT --start 40000000 --count 20000 [--jobs 22] [--fast]
        [--profile rgb_weak]

``--fast`` decodes with VIS, the tracker and one restore (deep search only
when there is no VIS), about 2.5 times quicker; the validation set uses
deep search.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

MAX_SHIFT = 48


def _luma(img: np.ndarray) -> np.ndarray:
    return img[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def align(dec: np.ndarray, clean: np.ndarray) -> tuple[int, float]:
    """Vertical shift ``dy`` (clean row = decoded row + dy) and its NCC."""
    a, b = _luma(dec), _luma(clean)
    if a.shape[1] != b.shape[1]:
        return 0, -1.0
    best = (0, -1.0)
    for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
        r0, r1 = max(0, -dy), min(a.shape[0], b.shape[0] - dy)
        if r1 - r0 < 16:
            continue
        x, y = a[r0:r1:2, ::2].ravel(), b[r0 + dy:r1 + dy:2, ::2].ravel()
        x, y = x - x.mean(), y - y.mean()
        den = float(np.sqrt((x * x).sum() * (y * y).sum()))
        if den > 0:
            c = float((x * y).sum()) / den
            if c > best[1]:
                best = (dy, c)
    return best


def place(dec: np.ndarray, shape: tuple[int, ...], dy: int) -> tuple[np.ndarray, int, int]:
    """``dec`` shifted into a black canvas of ``shape``; also the rows covered."""
    out = np.zeros(shape, np.uint8)
    r0, r1 = max(0, -dy), min(dec.shape[0], shape[0] - dy)
    if r1 > r0:
        out[r0 + dy:r1 + dy] = dec[r0:r1, :, :3]
    return out, r0 + dy, r1 + dy


def _fast(x: np.ndarray, fs: int, mode: str) -> np.ndarray | None:
    """VIS, the line tracker and one restore: the deep-search picture in most cases, faster."""
    from open_sstv.core.decoder import _line_grid
    from open_sstv.core.dsp_utils import sstv_bandpass
    from open_sstv.core.modes import MODE_TABLE, Mode
    from open_sstv.core.restore import restore_image
    from open_sstv.core.vis import detect_vis_afc

    f = sstv_bandpass(x, fs)
    vis = detect_vis_afc(f, fs)
    if vis is None:
        return None
    spec = MODE_TABLE[Mode(mode)]
    starts = _line_grid(spec, f, fs, vis.end, vis.offset_hz, refine=True)
    return restore_image(x, fs, spec, list(starts), vis.offset_hz, vis.snr_db, steer=True)


def _gen(args: tuple[int, str, bool, str | None]) -> tuple[int, float, bool]:
    from open_sstv.core.deep_search import deep_search
    from training.datagen.sample import make_sample

    seed, out, fast, profile = args
    t = time.time()
    d = make_sample(seed, profile=profile)
    x = np.clip(d["rx"] * 32767.0, -32768, 32767).astype(np.int16).astype(np.float64) / 32768.0
    meta = d["meta"]
    dec = _fast(x, d["fs"], meta["mode"]) if fast else None
    if dec is None:
        imgs = deep_search(x, d["fs"], denoise=True, steer=True)
        if imgs:
            dec = np.asarray(max(imgs, key=lambda r: (r.complete, r.lines)).image)
    info = {"seed": seed, "mode": meta["mode"], "snr_db": meta["snr_db"], "taps": meta["taps"],
            "glitches": len(meta["glitches"]), "cut": meta["cut"], "text": d["text"],
            "content_has_text": d["content_has_text"],
            "decoder": "fast" if fast and dec is not None else "deep"}
    ok = False
    if dec is not None:
        dy, ncc = align(dec, d["clean"])
        img, top, bottom = place(dec, d["clean"].shape, dy)
        info.update(dy=dy, ncc=round(ncc, 4), rows=[top, bottom])
        Image.fromarray(img).save(Path(out) / f"{seed}.png", optimize=False, compress_level=3)
        ok = True
    (Path(out) / f"{seed}.json").write_text(json.dumps(info, default=float))
    return seed, time.time() - t, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=40_000_000)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=22)
    ap.add_argument("--fast", action="store_true", help="VIS + tracker + one restore; deep search as fallback")
    ap.add_argument("--profile", choices=["rgb_weak"],
                    help="a narrower draw (``datagen.sample.PROFILES``)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in range(a.start, a.start + a.count) if not (out / f"{s}.json").exists()]
    t0, n_ok = time.time(), 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (_, _, ok) in enumerate(ex.map(_gen, [(s, str(out), a.fast, a.profile) for s in seeds], chunksize=4), 1):
            n_ok += ok
            if i % 200 == 0 or i == len(seeds):
                print(f"{i}/{len(seeds)}: {i / (time.time() - t0):.2f}/s, {n_ok} decoded", flush=True)


if __name__ == "__main__":
    main()
