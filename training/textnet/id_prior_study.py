"""Calibrate the station-ID prior (``textnet.apply_ids``) on validation lines.

For every validation line with a callsign in its label, the line is read
as the app reads it, then given an ID:

- the right call (the one on the line): how many misread calls it fixes;
- a wrong call (one from another line, as when a picture names the other
  station): how many readings it rewrites, which must stay near zero.

Reported for a range of margins (nats), by the edit distance between the
reading and the call.

    python -m training.textnet.id_prior_study --val ~/sstv-data/derived/tn_val
"""
from __future__ import annotations

import argparse
import random
from collections import Counter

import numpy as np

from open_sstv.core import callsign
from open_sstv.ml import textnet as tn
from training.textnet import data

MARGINS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)


def _calls(text: str) -> list[str]:
    return [t.text for t in callsign.tokens(text) if t.kind == "call"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    d = data.patches(a.val.split(","))
    recs = tn.load_weights()[1]
    rng = random.Random(0)
    all_calls = sorted({c for t in d["texts"] for c in _calls(t)})
    rows = []
    idx = [i for i, t in enumerate(d["texts"]) if _calls(t)]
    if a.limit:
        idx = idx[: a.limit]
    for i in idx:
        want = callsign.normalize(d["texts"][i])
        call = _calls(want)[0]
        logp = tn.read_logits(recs, tn.crop_line(d["patches"][i], d["boxes"][i]))
        text, lp, _ = tn.rerank(tn.beam_search(logp))
        wrong = rng.choice([c for c in all_calls if c not in _calls(want)])
        near = min((tn._edits(w, call) for w in text.split()), default=99)
        res = {"want": want, "call": call, "text": text, "near": near, "snr": d["snr"][i]}
        for m in MARGINS:
            t_right, _, hit = tn.apply_ids(logp, text, lp, [call], m)
            t_wrong, _, hit_w = tn.apply_ids(logp, text, lp, [wrong], m)
            res[m] = (call in t_right.split(), t_right == want, hit is not None,
                      t_wrong != text and wrong in t_wrong.split())
        rows.append(res)
    n = len(rows)
    base_calls = sum(r["call"] in r["text"].split() for r in rows)
    base_exact = sum(r["text"] == r["want"] for r in rows)
    print(f"{n} lines with a call; read right without an ID: call {base_calls / n:.3f}, "
          f"line {base_exact / n:.3f}")
    print("margin  call   line   confirmed  wrong-ID rewrites")
    for m in MARGINS:
        c = sum(r[m][0] for r in rows) / n
        e = sum(r[m][1] for r in rows) / n
        h = sum(r[m][2] for r in rows) / n
        w = sum(r[m][3] for r in rows)
        print(f"{m:6.1f}  {c:.3f}  {e:.3f}  {h:.3f}      {w}")
    print("misread calls by edit distance to the right call:",
          sorted(Counter(min(r["near"], 4) for r in rows if r["call"] not in r["text"].split()).items()))
    for m in (2.0, 4.0, 8.0):
        fixed = Counter(min(r["near"], 4) for r in rows
                        if r["call"] not in r["text"].split() and r[m][0])
        print(f"fixed at margin {m}:", sorted(fixed.items()))
    snr = np.array([r["snr"] for r in rows])
    for lo, hi in ((-99, 0), (0, 10), (10, 99)):
        sel = [r for r, s in zip(rows, snr, strict=True) if lo <= s < hi]
        if sel:
            print(f"SNR {lo}..{hi}: n {len(sel)}, call {np.mean([r['call'] in r['text'].split() for r in sel]):.3f}"
                  f" -> {np.mean([r[4.0][0] for r in sel]):.3f} at margin 4")


if __name__ == "__main__":
    main()
