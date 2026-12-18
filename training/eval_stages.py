"""Measure phase-1 stages on the generated validation shard, against labels.

For each sample: track lines as ``decode_wav`` does (VIS → ``_line_grid``),
then compare line starts with the generator's labels (after removing the
image's median offset, which is the multipath convention, not an error) and
compare ``restore_image`` output with the clean picture, for each variant.

    python -m training.eval_stages [--n 300] [--jobs 16] [--variants base,align]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from training.common import DERIVED

SHARD = DERIVED / "val_shard2"

# name -> restore_image keyword arguments
VARIANTS: dict[str, dict] = {
    "base": {"row_check": False},
    "rows": {"row_check": True},
}


def _one(args: tuple[int, list[str]]) -> dict | None:
    from open_sstv.core.decoder import _line_grid
    from open_sstv.core.dsp_utils import sstv_bandpass
    from open_sstv.core.modes import MODE_TABLE, Mode
    from open_sstv.core.restore import restore_image
    from open_sstv.core.vis import detect_vis_afc

    seed, variants = args
    z = np.load(SHARD / f"{seed}.npz")
    side = json.loads((SHARD / f"{seed}.json").read_text())
    meta = side["meta"]
    fs = 48_000
    x = z["rx"].astype(np.float64) / 32768.0
    labels, clean = z["line_starts_centroid"], z["clean"]
    spec = MODE_TABLE[Mode(meta["mode"])]
    f = sstv_bandpass(x, fs)
    vis = detect_vis_afc(f, fs)
    if vis is None or labels.size == 0:
        return None
    starts = np.asarray(_line_grid(spec, f, fs, vis.end, vis.offset_hz, refine=True), np.float64)
    n = min(starts.size, labels.size)
    if n < spec.height:
        return None
    starts, labels = starts[:n], labels[:n]
    # Pixel duration of the luma scan, to express errors in pixels.
    from open_sstv.core.restore import _layout

    spp = _layout(spec)[1][0][1] / 1000.0 * fs / spec.width
    ok = np.isfinite(labels)

    def terr(s: np.ndarray) -> dict:
        e = (s - labels)[ok]
        e = e - np.median(e)
        a = np.abs(e) / spp
        return {"med_px": float(np.median(a)), "p90_px": float(np.percentile(a, 90)),
                "frac_gt1px": float((a > 1).mean()), "frac_gt3px": float((a > 3).mean())}

    e_full = (starts - labels)[ok]
    e_full = np.abs(e_full - np.median(e_full)) / spp
    out = {"bad_lines": int((e_full > 3).sum()), "seed": seed, "mode": meta["mode"], "snr": meta["snr_db"], "glitch": bool(meta["glitches"]),
           "timing": {"base": terr(starts)},
           "psnr": {}, "text_psnr": {}}
    tmask = np.zeros(clean.shape[:2], bool)
    for t in side["text"]:
        x0, y0, x1, y1 = t["box"]
        tmask[y0:y1, x0:x1] = True
    for v in variants:
        img = restore_image(x, fs, spec, list(starts), vis.offset_hz, vis.snr_db, **VARIANTS[v])
        if img is None:
            continue
        h = min(img.shape[0], clean.shape[0])
        d = (img[:h].astype(np.float64) - clean[:h].astype(np.float64)) ** 2
        out["psnr"][v] = float(10 * np.log10(255.0**2 / max(d.mean(), 1e-9)))
        if tmask[:h].any():
            out["text_psnr"][v] = float(10 * np.log10(255.0**2 / max(d[tmask[:h]].mean(), 1e-9)))
    return out


def summarise(rows: list[dict]) -> str:
    lines = []
    bands = [("< 3 dB", -99, 3), ("3–10 dB", 3, 10), ("10–20 dB", 10, 20), ("> 20 dB", 20, 99)]
    variants = sorted({v for r in rows for v in r["psnr"]})
    lines.append(f"{'SNR band':10s} {'n':>4s}  timing p90 px (>1px)  " + "  ".join(f"{v:>8s}" for v in variants))
    for name, lo, hi in bands + [("glitched", None, None), ("all", -99, 99)]:
        if lo is None:
            rs = [r for r in rows if r["glitch"]]
        else:
            rs = [r for r in rows if lo <= r["snr"] < hi]
        if not rs:
            continue
        tb = np.mean([r["timing"]["base"]["p90_px"] for r in rs])
        fb = 100 * np.mean([r["timing"]["base"]["frac_gt1px"] for r in rs])
        ps = "  ".join(f"{np.mean([r['psnr'][v] for r in rs if v in r['psnr']]):8.2f}" for v in variants)
        ps += "   text: " + "  ".join(
            f"{np.mean([r['text_psnr'][v] for r in rs if v in r['text_psnr']] or [np.nan]):6.2f}" for v in variants)
        lines.append(f"{name:10s} {len(rs):4d}  {tb:5.2f} ({fb:4.1f}%)  {ps}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--variants", default="base,align")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = sorted(int(p.stem) for p in SHARD.glob("*.npz"))[: a.n]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for r in ex.map(_one, [(s, a.variants.split(",")) for s in seeds]) if r]
    if a.out:
        Path(a.out).write_text(json.dumps(rows))
    print(summarise(rows))


if __name__ == "__main__":
    main()
