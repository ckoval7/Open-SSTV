"""Build TextNet training examples: decoded pictures with their text boxes.

Each example is one generated transmission decoded the way Decode Audio
decodes it (``deep_search`` with the denoiser and the LineNet steer), then
aligned to the clean picture so the generator's text boxes fit it. Written
per seed:

- ``<seed>.png``: the decoded picture in clean-picture coordinates (rows
  the decode didn't reach are black);
- ``<seed>.json``: the text items (string and glyph box), the vertical
  shift and NCC of the alignment, the rows covered, mode and SNR;
- with ``--audio``, ``<seed>.aud.npz``: the audio planes
  (``ml.audio_planes``) around each text item, cut as ``data.patches``
  cuts the picture (item ``k`` as ``hi<k>``, ``lo<k>``);
- with ``--keep``, for fast decodes, ``<seed>.full.npz``: the received audio (int16), the
  whole picture's audio planes and where each scan was read (line starts,
  scan offsets), so new audio inputs can be tried without simulating and
  decoding again. About 10 MB each: keep them on the generation box.

    python -m training.textnet.make_data OUT --start 40000000 --count 20000 [--jobs 22] [--fast]
        [--profile rgb_weak] [--audio [--keep]]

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


def _fast(x: np.ndarray, fs: int, mode: str, audio: list | None = None) -> np.ndarray | None:
    """VIS, the line tracker and one restore: the deep-search picture in most cases, faster.

    ``audio``, when given, gets the picture's audio planes.
    """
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
    reads: list = []
    img = restore_image(x, fs, spec, list(starts), vis.offset_hz, vis.snr_db, steer=True, reads=reads,
                        sharp=False)
    if img is not None and audio is not None and reads:
        from open_sstv.ml.audio_planes import audio_planes

        audio.append((audio_planes(x, fs, spec, reads[0]), reads[0]))
    return img


def _audio_cuts(planes, items: list[dict], shape: tuple[int, ...], dy: int) -> dict[str, np.ndarray]:
    """The audio planes around each text item, cut as ``data.patches`` cuts the picture."""
    from training.textnet.data import MARGIN

    moved = planes.shifted(shape[0], dy)
    out: dict[str, np.ndarray] = {"ycc": np.array(planes.ycc)}
    for k, t in enumerate(items):
        x0, y0, x1, y1 = t["box"]
        m = int(np.ceil(MARGIN * (y1 - y0)))
        px0, py0 = max(0, x0 - m), max(0, y0 - m)
        px1, py1 = min(shape[1], x1 + m), min(shape[0], y1 + m)
        q = moved.cut(py0, py1, px0, px1).to_bytes()
        out[f"hi{k}"], out[f"lo{k}"] = q["hi"], q["lo"]
    return out


def _gen(args: tuple[int, str, bool, str | None, bool, bool, bool]) -> tuple[int, float, bool]:
    from open_sstv.core.deep_search import deep_search
    from training.datagen.sample import make_sample

    seed, out, fast, profile, want_audio, keep, planes_only = args
    t = time.time()
    d = make_sample(seed, profile=profile)
    pcm = np.clip(d["rx"] * 32767.0, -32768, 32767).astype(np.int16)
    x = pcm.astype(np.float64) / 32768.0
    meta = d["meta"]
    aud: list | None = [] if want_audio else None
    dec = _fast(x, d["fs"], meta["mode"], aud) if fast else None
    how = "fast" if dec is not None else "deep"
    if dec is None:
        imgs = deep_search(x, d["fs"], denoise=True, steer=True, audio_planes=want_audio)
        if imgs:
            best = max(imgs, key=lambda r: (r.complete, r.lines))
            dec = np.asarray(best.image)
            if want_audio and best.audio is not None:
                aud = [(best.audio, None)]
    info = {"seed": seed, "mode": meta["mode"], "snr_db": meta["snr_db"], "taps": meta["taps"],
            "glitches": len(meta["glitches"]), "cut": meta["cut"], "text": d["text"],
            "content_has_text": d["content_has_text"],
            "decoder": how}
    ok = False
    if dec is not None and dec.shape[1] != d["clean"].shape[1]:
        info["wrong_width"] = int(dec.shape[1])   # decoded as another mode: nothing to align
        dec = None
    if dec is not None:
        dy, ncc = align(dec, d["clean"])
        img, top, bottom = place(dec, d["clean"].shape, dy)
        info.update(dy=dy, ncc=round(ncc, 4), rows=[top, bottom])
        Image.fromarray(img).save(Path(out) / f"{seed}.png", optimize=False, compress_level=3)
        if aud and ncc >= 0.4:
            planes, reads = aud[0]
            np.savez_compressed(Path(out) / f"{seed}.aud.npz",
                                **_audio_cuts(planes, d["text"], d["clean"].shape, dy))
            if keep and reads is not None:
                np.savez_compressed(Path(out) / f"{seed}.full.npz", pcm=pcm, fs=d["fs"], dy=dy,
                                    starts=reads.starts, scans=np.array(reads.scans),
                                    family=reads.family, snr=reads.snr, **planes.to_bytes())
        if aud and planes_only and ncc >= 0.4:
            moved = aud[0][0].shifted(img.shape[0], dy)
            if moved.lo.shape[2] == img.shape[1]:
                np.savez_compressed(Path(out) / f"{seed}.det.npz", **moved.to_bytes())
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
    ap.add_argument("--profile", choices=["rgb_weak", "big_text", "stacked", "varied", "onair"],
                    help="a narrower draw (``datagen.sample.PROFILES``)")
    ap.add_argument("--audio", action="store_true", help="also write the audio planes around the text")
    ap.add_argument("--keep", action="store_true", help="also write the audio and whole-picture planes")
    ap.add_argument("--planes", action="store_true",
                    help="with --audio, also write the whole picture's audio planes (<seed>.det.npz, about 1 MB)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in range(a.start, a.start + a.count) if not (out / f"{s}.json").exists()]
    t0, n_ok = time.time(), 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (_, _, ok) in enumerate(ex.map(_gen, [(s, str(out), a.fast, a.profile, a.audio, a.keep, a.planes) for s in seeds], chunksize=4), 1):
            n_ok += ok
            if i % 200 == 0 or i == len(seeds):
                print(f"{i}/{len(seeds)}: {i / (time.time() - t0):.2f}/s, {n_ok} decoded", flush=True)


if __name__ == "__main__":
    main()
