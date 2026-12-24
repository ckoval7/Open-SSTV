"""Score text reading on other stations' receives whose sender is known from the digital ID.

    python -m training.textnet.offair_ids [--rec R.npz,...] [--det D.npz] [--edges E.npz]

The pictures come from a public receive archive (no audio). The receiving
software printed the sender's FSK ID on a strip along the bottom edge:
``DERIVED/offair_ids/labels.json`` holds it, and the strip is cut off before
reading. Kept for evaluation, never trained on. The sender's call may not be
in the picture, or not legible, so compare models here; the share isn't a
recognition rate.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
from PIL import Image

from open_sstv.core import callsign
from open_sstv.ml import runtime as rt
from open_sstv.ml import textnet as tn
from training.common import DATA, DERIVED
from training.textnet import gpu
from training.textnet.eval_real import _clean

PICTURES = DATA / "downloads" / "vk7krj_sample"
STRIP = 13  # rows


def score(weights, rows: list | None = None) -> dict:
    calls = json.loads((DERIVED / "offair_ids" / "labels.json").read_text())["calls"]
    n: Counter = Counter(pictures=len(calls))
    for name, call in calls.items():
        rgb = np.asarray(Image.open(PICTURES / name).convert("RGB"))[:-STRIP]
        reads = tn.read_text(rgb, weights)
        for kind, rs in (("any", reads), ("confident", [r for r in reads if r.confident])):
            n[f"id_{kind}"] += any(call in _clean(r.text).replace(" ", "") for r in rs)
        n["confident_calls"] += len({t.text for r in reads if r.confident
                                     for t in callsign.tokens(_clean(r.text)) if t.kind == "call"})
        n["lines"] += len(reads)
        if rows is not None:
            rows.append((name, call, [(r.marked, round(r.confidence, 2)) for r in reads]))
    return dict(n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec")
    ap.add_argument("--det")
    ap.add_argument("--edges", help="line-edge weights to use instead of the shipped ones")
    ap.add_argument("--rows", action="store_true")
    a = ap.parse_args()
    gpu.install()
    det, rec = tn.load_weights()
    if a.det:
        det = rt.load(a.det)
    if a.rec:
        rec = tuple(rt.load(f) for f in a.rec.split(","))
    if a.edges:
        shipped, edges = tn._load, rt.load(a.edges)
        tn._load = lambda f: edges if f == tn.EDGE_FILE else shipped(f)
    rows: list = []
    print(json.dumps(score((det, rec), rows)))
    for r in rows if a.rows else ():
        print(*r, sep=" | ")


if __name__ == "__main__":
    main()
