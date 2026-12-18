"""Which line timing gives the best picture under multipath?

Decodes each multipath sample of the validation shard with ``restore_image``
using the tracker's starts, oracle starts from each label (first path,
power-weighted centroid, dominant path), and LineNet's steer. The best
oracle is the label a timing model should learn.

    python -m training.oracle_timing [--n 1000] [--jobs 24] [--all]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from training.common import DERIVED

SHARD = DERIVED / "val_shard2"
KINDS = ("tracker", "first", "centroid", "dominant", "dom_line", "linenet")
ALL = False


def _one(seed: int) -> dict | None:
    from open_sstv.core.decoder import _line_grid
    from open_sstv.core.dsp_utils import sstv_bandpass
    from open_sstv.core.modes import MODE_TABLE, Mode
    from open_sstv.core.restore import restore_image
    from open_sstv.core.vis import detect_vis_afc

    meta = json.loads((SHARD / f"{seed}.json").read_text())["meta"]
    taps = meta["taps"]
    if not ALL and (len(taps) < 2 or not any(t[2] > 0 for t in taps)):
        return None
    z = np.load(SHARD / f"{seed}.npz")
    if z["line_starts"].size == 0:
        return None
    fs = 48_000
    x = z["rx"].astype(np.float64) / 32768.0
    spec = MODE_TABLE[Mode(meta["mode"])]
    f = sstv_bandpass(x, fs)
    vis = detect_vis_afc(f, fs)
    if vis is None:
        return None
    tr = np.asarray(_line_grid(spec, f, fs, vis.end, vis.offset_hz, refine=True), np.float64)
    n = min(tr.size, z["line_starts"].size)
    if n < spec.height:
        return None
    starts = {"tracker": tr[:n], "first": z["line_starts"][:n],
              "centroid": z["line_starts_centroid"][:n], "dominant": z["line_starts_dominant"][:n]}
    if any(not np.all(np.isfinite(s)) for s in starts.values()):
        return None  # glitch-dropped lines; leave those to the glitch study
    clean = z["clean"].astype(np.float64)
    out = {"seed": seed, "mode": meta["mode"], "snr": meta["snr_db"], "taps": taps,
           "frac_second": float(np.mean(starts["dominant"] != starts["first"]))}
    starts["dom_line"] = _dom_line(meta, z, spec)[:n]
    starts["linenet"] = starts["tracker"]
    for k, s in starts.items():
        img = restore_image(x, fs, spec, list(np.round(s).astype(int)), vis.offset_hz, vis.snr_db,
                            steer=k == "linenet")
        h = min(img.shape[0], clean.shape[0])
        out[k] = float(10 * np.log10(255.0**2 / np.mean((img[:h] - clean[:h]) ** 2)))
    return out


def _dom_line(meta: dict, z, spec) -> np.ndarray:
    """Per-line dominant-path starts, rebuilt from the sample's saved channel."""
    import re

    from hfchannel.channel import Tap

    from training.datagen.sample import GEN_FS, UP, line_dominant_delay

    reprs = re.findall(r"Tap\((?:[^()]|\([^()]*\))*\)", meta["channel"])
    taps = [eval(t, {"Tap": Tap, "np": np}) for t in reprs]  # noqa: S307 - our own repr
    first = z["line_starts"] / UP
    span = spec.line_time_ms / 1000 * GEN_FS
    d = line_dominant_delay(taps, z["rx"].size // UP, meta["channel_seed"], first, span)
    return (first + d) * UP


def _init(all_: bool, weights: str = "") -> None:
    global ALL
    ALL = all_
    if weights:
        from open_sstv.ml import linenet

        linenet.WEIGHTS_FILES = tuple(weights.split(","))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--all", action="store_true", help="include single-path samples")
    ap.add_argument("--weights", default="", help="LineNet weight files to average (comma list)")
    a = ap.parse_args()
    global ALL
    ALL = a.all
    seeds = sorted(int(p.stem) for p in SHARD.glob("*.npz"))[: a.n]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.all, a.weights)) as ex:
        rows = [r for r in ex.map(_one, seeds) if r]
    print(f"{len(rows)} multipath samples")
    single = [r for r in rows if len(r["taps"]) < 2 or not any(t[2] > 0 for t in r["taps"])]
    if single:
        print(f"{'single path':38s} n={len(single):3d}  "
              + "  ".join(f"{k} {np.mean([r[k] for r in single]):6.2f}" for k in KINDS))
    rows = [r for r in rows if r not in single]
    flutter = [r for r in rows if max(t[2] for t in r["taps"]) >= 5.0]
    if flutter:
        print(f"{'flutter (spread >= 5 Hz)':38s} n={len(flutter):3d}  "
              + "  ".join(f"{k} {np.mean([r[k] for r in flutter]):6.2f}" for k in KINDS))
    for lo, hi, name in ((0.0, 0.05, "first path dominates ≥95% of lines"),
                         (0.05, 0.3, "second path dominates 5–30%"),
                         (0.3, 1.01, "second path dominates >30%")):
        rs = [r for r in rows if lo <= r["frac_second"] < hi]
        if not rs:
            continue
        means = {k: np.mean([r[k] for r in rs]) for k in KINDS}
        wins = {k: sum(max(KINDS, key=lambda q: r[q]) == k for r in rs) for k in KINDS}
        print(f"{name:38s} n={len(rs):3d}  " + "  ".join(f"{k} {means[k]:6.2f} ({wins[k]})" for k in KINDS))


if __name__ == "__main__":
    main()
