"""Score receive-path variants on three tracks.

1. ``corpus``: the fixed hfchannel corpus (``~/hf-channel-sim/corpus``), PSNR
   against the reference per preset and SNR.
2. ``text``: an hfchannel corpus of a callsign card (``make-text-corpus``),
   with exact text boxes. Scores whole-image PSNR and PSNR inside the text
   boxes, a proxy for legibility until the OCR model exists.
3. ``onair``: the meme_sources transmissions with a WAV and a usable
   registration. Each variant decodes the WAV; PSNR is measured against the
   registered original inside the agreement mask, after the same small shift
   search the pairing used.

A variant is a function ``(samples, fs) -> PIL.Image | None``; add new ones to
``VARIANTS``. Results go to ``$OPEN_SSTV_DATA/derived/bench/<label>.json``.

    python -m training.bench make-text-corpus
    python -m training.bench run --variants live,deep,deep_restore [--tracks corpus,text,onair]
    python -m training.bench table bench/<a>.json [bench/<b>.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from training.common import DERIVED, MEMES, ONAIR, read_wav

HF_CORPUS = Path(os.environ.get("HF_CORPUS", Path.home() / "hf-channel-sim" / "corpus"))
TEXT_CORPUS = DERIVED / "text_corpus"
OUT = DERIVED / "bench"


# --------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------

def _live(x, fs):
    from open_sstv.core.decoder import decode_wav

    d = decode_wav(x, fs)
    return None if d is None else d.image


def _steer_cfg(files: tuple[str, ...], ms: float) -> None:
    from open_sstv.ml import linenet

    linenet.WEIGHTS_FILES = files
    linenet.DEADBAND_MS = ms


def _deadband(ms: float) -> None:
    from open_sstv.ml import linenet

    linenet.DEADBAND_MS = ms


def _deep(x, fs, restore, steer=False):
    """Deep search's picture, or with ``restore`` the smoother copy TextNet reads."""
    from open_sstv.core.deep_search import deep_search

    imgs = deep_search(x, fs, steer=steer, audio_planes=restore)
    if not imgs:
        return None
    best = max(imgs, key=lambda d: (d.complete, d.lines))
    return Image.fromarray(best.text_rgb) if best.text_rgb is not None else best.image


VARIANTS = {
    "live": _live,
    "deep": lambda x, fs: _deep(x, fs, False),
    "deep_restore": lambda x, fs: _deep(x, fs, True),
    "deep_steer": lambda x, fs: _deep(x, fs, True, steer=True),
    **{f"deep_steer_db{t:g}": (lambda t: lambda x, fs: _deadband(t) or _deep(x, fs, True, steer=True))(t)
       for t in (0, 0.06, 0.1, 0.15, 0.2)},
    **{f"deep_steer_{name}_db{t:g}": (lambda f, t: lambda x, fs: _steer_cfg(f, t) or _deep(x, fs, True, steer=True))(f, t)
       for name, f in (("line", ("linenet.npz",)), ("sync", ("linenet_sync.npz",)),
                       ("ens", ("linenet.npz", "linenet_sync.npz")))
       for t in (0.1, 0.15)},
}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def psnr(a, b, mask=None) -> float:
    d = (np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2
    if mask is not None:
        d = d[mask]
    if d.size == 0:
        return float("nan")
    mse = float(d.mean())
    return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


def best_shift_psnr(dec: np.ndarray, ref: np.ndarray, mask: np.ndarray, r: int = 3) -> tuple[float, tuple[int, int]]:
    best = (-1.0, (0, 0))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            v = psnr(_shift(dec, dy, dx), ref, mask)
            if v > best[0]:
                best = (v, (dy, dx))
    return best


# --------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------

def _corpus_jobs(root: Path, track: str) -> list[dict]:
    m = json.loads((root / "manifest.json").read_text())
    boxes = json.loads((root / "text_boxes.json").read_text()) if (root / "text_boxes.json").exists() else {}
    return [dict(track=track, id=e["id"], wav=str(root / e["wav"]), ref=str(root / e["ref"]),
                 mode=e["mode"], preset=e["preset"], snr=e["snr"], boxes=boxes.get(e["mode"]))
            for e in m["entries"]]


def _onair_jobs() -> list[dict]:
    pairs = json.loads((DERIVED / "pairs.json").read_text())
    reg = json.loads((DERIVED / "registration.json").read_text())
    jobs, seen = [], set()
    for p in pairs:
        r = reg.get(p["received"], {})
        # One job per transmission, using the test-build decode's registration.
        if not p.get("wav") or not r.get("usable") or p.get("verified") is False or p["build"] != "test":
            continue
        if p["wav"] in seen:
            continue
        seen.add(p["wav"])
        stem = Path(p["received"]).stem
        jobs.append(dict(track="onair", id=p["folder"] + "/" + stem, wav=str(ONAIR / p["wav"]),
                         ref=str(DERIVED / "register" / f"{stem}__ref.png"),
                         mask=str(DERIVED / "register" / f"{stem}__mask.png"),
                         rx_png=str(MEMES / p["received"]), mode=p["mode"], preset="onair", snr=None))
    return jobs


def _run(job_variant: tuple[dict, str]) -> dict:
    job, vname = job_variant
    t = time.time()
    x, fs = read_wav(job["wav"])
    try:
        img = VARIANTS[vname](x, fs)
    except Exception as e:  # noqa: BLE001 - a crash is a result
        return {**job, "variant": vname, "error": repr(e)[:300], "secs": time.time() - t}
    res = {**job, "variant": vname, "secs": round(time.time() - t, 2), "decoded": img is not None}
    if img is None:
        return res
    dec = np.asarray(img.convert("RGB"))
    ref = np.asarray(Image.open(job["ref"]).convert("RGB"))
    if dec.shape != ref.shape:
        res["shape_mismatch"] = [dec.shape, ref.shape]
        return res
    if job["track"] == "onair":
        mask = np.asarray(Image.open(job["mask"]).convert("L")) > 0
        # Align to the live decode the registration was made on.
        live = np.asarray(Image.open(job["rx_png"]).convert("RGB"))
        _, (dy, dx) = best_shift_psnr(dec, live, np.ones(mask.shape, bool), r=4)
        res["psnr"] = round(psnr(_shift(dec, dy, dx), ref, mask), 3)
        res["align"] = [dy, dx]
    else:
        res["psnr"] = round(psnr(dec, ref), 3)
        if job.get("boxes"):
            m = np.zeros(ref.shape[:2], bool)
            for b in job["boxes"]:
                x0, y0, x1, y1 = b["box"]
                m[y0:y1, x0:x1] = True
            res["text_psnr"] = round(psnr(dec, ref, m), 3)
    return res


# --------------------------------------------------------------------------
# Text corpus
# --------------------------------------------------------------------------

def make_text_card(seed: int = 7) -> tuple[Image.Image, list[dict]]:
    """A fixed 640×496 card: a photo-like background and ham text at many sizes."""
    from training.datagen.content import procedural
    from training.datagen.text import _draw_one, font

    rng = random.Random(seed)
    img = procedural((640, 496), rng)
    spec = [  # text, style, font, size, (x, y)
        ("CQ CQ DE KD0YTE", "bar", "consolab.ttf", 26, (8, 8)),
        ("K1FRA", "rainbow_shadow", "ariblk.ttf", 64, (12, 52)),
        ("VE2JCW", "extrude", "timesbd.ttf", 56, (330, 60)),
        ("De KAØRG Ron", "plain", "timesbd.ttf", 40, (24, 150)),
        ("UR 595 TNX", "outline", "arialbd.ttf", 30, (360, 160)),
        ("FN42ab", "emboss", "verdanab.ttf", 24, (420, 220)),
        ("73 DE VA3RTG", "rainbow_shadow", "arialbd.ttf", 34, (20, 230)),
        ("AE0BE", "extrude", "ariblk.ttf", 44, (24, 300)),
        ("N9XYZ/P", "plain", "arial.ttf", 18, (300, 300)),
        ("OP: Corey QTH OHIO", "banner", "tahoma.ttf", 16, (300, 340)),
        ("THINK OF THIS SQUIRREL", "meme", "impact.ttf", 40, (90, 400)),
        ("MMSSTV Ver 1.13", "banner", "micross.ttf", 12, (480, 470)),
    ]
    items = []
    for text, style, fname, size, xy in spec:
        box = _draw_one(img, text, xy, font(fname, size), style, rng)
        items.append({"text": text, "box": list(box), "style": style, "size": size})
    return img, items


def make_text_corpus(jobs: int) -> None:
    from hfchannel import sstv as hfsstv
    from hfchannel.corpus import build_corpus

    img, items = make_text_card()
    TEXT_CORPUS.mkdir(parents=True, exist_ok=True)
    img.save(TEXT_CORPUS / "card.png")
    man = json.loads((HF_CORPUS / "manifest.json").read_text())
    build_corpus(TEXT_CORPUS, modes=man["modes"], presets=list(man["presets"]), snrs=man["snrs"],
                 seeds=man["seeds"], image=TEXT_CORPUS / "card.png", jobs=jobs)
    boxes = {}
    for mode in man["modes"]:
        w, h = hfsstv.get_mode(mode).size
        sx, sy = w / img.width, h / img.height
        boxes[mode] = [{**it, "box": [int(it["box"][0] * sx), int(it["box"][1] * sy),
                                      math.ceil(it["box"][2] * sx), math.ceil(it["box"][3] * sy)]}
                       for it in items]
    (TEXT_CORPUS / "text_boxes.json").write_text(json.dumps(boxes, indent=1, ensure_ascii=False))
    print(f"text corpus in {TEXT_CORPUS}")


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def table(docs: list[dict]) -> str:
    rows = defaultdict(dict)
    for doc in docs:
        for r in doc["results"]:
            key = (r["track"], r["preset"], "" if r["snr"] is None else f"{r['snr']:g}")
            cell = rows[key].setdefault(r["variant"], [])
            cell.append(r)
    variants = sorted({r["variant"] for d in docs for r in d["results"]})
    lines = [f"{'track':6s} {'preset':20s} {'snr':>4s} " + " ".join(f"{v:>24s}" for v in variants),
             f"{'':32s} " + " ".join(f"{'ok  psnr  text':>24s}" for _ in variants)]
    for key in sorted(rows):
        out = []
        for v in variants:
            rs = rows[key].get(v, [])
            if not rs:
                out.append(f"{'-':>24s}")
                continue
            ok = sum(1 for r in rs if r.get("psnr") is not None)
            ps = [r["psnr"] for r in rs if r.get("psnr") is not None]
            tp = [r["text_psnr"] for r in rs if r.get("text_psnr") is not None]
            # Failed decodes count as 0 dB so a variant cannot win by refusing.
            mean = sum(ps) / len(rs) if rs else float("nan")
            tmean = (sum(tp) / len(rs)) if tp else float("nan")
            out.append(f"{ok:>3d}/{len(rs):<3d} {mean:6.2f} {tmean:6.2f}".rjust(24))
        lines.append(f"{key[0]:6s} {key[1]:20s} {key[2]:>4s} " + " ".join(out))
    return "\n".join(lines)


def compare(a: dict, b: dict, rename: dict[str, str] | None = None) -> str:
    """Per-track, per-variant change from run ``a`` to run ``b`` on shared items.

    ``rename`` maps a variant of ``b`` to the one of ``a`` it is paired with.
    """
    rename = rename or {}
    ka = {(r["track"], r["id"], r["variant"]): r for r in a["results"]}
    agg: dict = defaultdict(list)
    for r in b["results"]:
        k = (r["track"], r["id"], rename.get(r["variant"], r["variant"]))
        if k not in ka:
            continue
        ra = ka[k]
        pa, pb = ra.get("psnr") or 0.0, r.get("psnr") or 0.0
        ta, tb = ra.get("text_psnr"), r.get("text_psnr")
        dt = (tb - ta) if ta is not None and tb is not None else float("nan")
        agg[(k[0], k[2])].append((pb - pa, dt, ra.get("psnr") is None, r.get("psnr") is None))
    lines = [f"{a['label']} → {b['label']}",
             f"{'track':6s} {'variant':13s} {'n':>4s} {'ΔPSNR':>7s} {'worst':>6s} {'best':>6s} {'Δtext':>6s}  fails"]
    for (tr, v), xs in sorted(agg.items()):
        d = np.array([x[0] for x in xs])
        t = np.array([x[1] for x in xs])
        tm = float(np.nanmean(t)) if np.isfinite(t).any() else float("nan")
        lines.append(f"{tr:6s} {v:13s} {len(xs):4d} {d.mean():+7.3f} {d.min():+6.2f} {d.max():+6.2f} "
                     f"{tm:+6.3f}  {sum(x[2] for x in xs)}→{sum(x[3] for x in xs)}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-text-corpus")
    p.add_argument("--jobs", type=int, default=16)
    p = sub.add_parser("run")
    p.add_argument("--variants", default="live,deep,deep_restore")
    p.add_argument("--tracks", default="corpus,text,onair")
    p.add_argument("--presets", default="", help="only these presets (comma list); onair counts as one")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--label", default=None)
    p = sub.add_parser("table")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--rename", default="", help="b_variant=a_variant,... to pair different names")
    a = ap.parse_args()

    if a.cmd == "make-text-corpus":
        make_text_corpus(a.jobs)
        return
    if a.cmd == "compare":
        rename = dict(kv.split("=") for kv in a.rename.split(",") if kv)
        print(compare(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text()), rename))
        return
    if a.cmd == "table":
        print(table([json.loads(Path(f).read_text()) for f in a.files]))
        return

    jobs = []
    tracks = a.tracks.split(",")
    if "corpus" in tracks:
        jobs += _corpus_jobs(HF_CORPUS, "corpus")
    if "text" in tracks:
        jobs += _corpus_jobs(TEXT_CORPUS, "text")
    if "onair" in tracks:
        jobs += _onair_jobs()
    if a.presets:
        jobs = [j for j in jobs if j["preset"] in a.presets.split(",")]
    work = [(j, v) for j in jobs for v in a.variants.split(",")]
    # Longest first keeps the pool busy at the end.
    work.sort(key=lambda jv: -os.path.getsize(jv[0]["wav"]))
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, r in enumerate(ex.map(_run, work), 1):
            results.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(work)} ({time.time() - t0:.0f} s)", flush=True)
    label = a.label or time.strftime("%Y%m%d-%H%M%S")
    OUT.mkdir(parents=True, exist_ok=True)
    doc = {"label": label, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": results}
    (OUT / f"{label}.json").write_text(json.dumps(doc, indent=1, default=str))
    print(table([doc]))
    print(f"\nwrote {OUT / (label + '.json')} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
