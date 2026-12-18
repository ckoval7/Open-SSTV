"""Does TextNet's legibility pick the better of two decodes of the same recording?

For each callsign-card recording decoded with and without the LineNet steer
(``eval_real decode`` and ``decode --no-steer``): find text in both, take
the best reading of each line from either decode, and score each decode
by the CTC log-likelihood of those same strings. The critic keeps the
decode that scores higher. Reported: text-box and whole-picture PSNR for
always-steer, never-steer, the critic's choice and the oracle (the better
text-box PSNR), plus exact line reads.

    python -m training.textnet.critic_study --det D.npz --rec R.npz
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image

from open_sstv.core import callsign
from open_sstv.ml import runtime as rt
from open_sstv.ml import textnet as tn
from training.common import psnr
from training.textnet.eval_real import CARD, DECODED, _iou

NOSTEER = CARD / "decoded_nosteer"


def _fit(img: np.ndarray, shape) -> np.ndarray:
    out = np.zeros(shape, np.uint8)
    h = min(shape[0], img.shape[0])
    out[:h] = img[:h, : shape[1], :3]
    return out


def legibility_pair(a: np.ndarray, b: np.ndarray, det, rec) -> tuple[float, float]:
    """Summed log-likelihood of the shared best readings under ``a`` and under ``b``."""
    boxes = [bx for bx, _ in tn.boxes_from_map(tn.detect_map(det, a), a.shape[:2])]
    for bx, _ in tn.boxes_from_map(tn.detect_map(det, b), b.shape[:2]):
        if all(_iou(bx, o) < 0.5 for o in boxes):
            boxes.append(bx)
    sa = sb = 0.0
    for bx in boxes:
        la = tn.recognize_logits(rec, tn.crop_line(a, bx))
        lb = tn.recognize_logits(rec, tn.crop_line(b, bx))
        cands = tn.beam_search(la) + tn.beam_search(lb)
        text = tn.rerank(cands)[0]
        if not text:
            continue
        sa += tn.ctc_log_likelihood(la, text)
        sb += tn.ctc_log_likelihood(lb, text)
    return sa, sb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--rec", required=True)
    a = ap.parse_args()
    det, rec = rt.load(a.det), rt.load(a.rec)
    m = json.loads((CARD / "manifest.json").read_text())
    boxes = json.loads((CARD / "text_boxes.json").read_text())
    res = {k: {"text": [], "whole": [], "exact": []} for k in ("steer", "nosteer", "critic", "oracle")}
    picks = []
    for e in m["entries"]:
        name = e["id"].replace("/", "__") + ".png"
        if not (DECODED / name).exists() or not (NOSTEER / name).exists():
            continue
        ref = np.asarray(Image.open(CARD / e["ref"]).convert("RGB"))
        mask = np.zeros(ref.shape[:2], bool)
        for b in boxes[e["mode"]]:
            x0, y0, x1, y1 = b["box"]
            mask[y0:y1, x0:x1] = True
        imgs = {k: _fit(np.asarray(Image.open(d / name).convert("RGB")), ref.shape)
                for k, d in (("steer", DECODED), ("nosteer", NOSTEER))}
        stats = {}
        for k, im in imgs.items():
            exact = []
            for b in boxes[e["mode"]]:
                r = tn.read_line(im, tuple(b["box"]), rec)
                exact.append(callsign.normalize(r.text) == callsign.normalize(b["text"]))
            stats[k] = (psnr(im, ref, mask), psnr(im, ref), float(np.mean(exact)))
        ls, ln = legibility_pair(imgs["steer"], imgs["nosteer"], det, rec)
        crit = "steer" if ls >= ln else "nosteer"
        orac = "steer" if stats["steer"][0] >= stats["nosteer"][0] else "nosteer"
        picks.append((e["preset"], crit, orac, round(stats["steer"][0] - stats["nosteer"][0], 2)))
        for k, src in (("steer", "steer"), ("nosteer", "nosteer"), ("critic", crit), ("oracle", orac)):
            res[k]["text"].append(stats[src][0])
            res[k]["whole"].append(stats[src][1])
            res[k]["exact"].append(stats[src][2])
    print(f"{len(picks)} recordings")
    for k, v in res.items():
        print(f"{k:8s} text-box PSNR {np.mean(v['text']):.3f}  whole {np.mean(v['whole']):.3f}  "
              f"exact lines {np.mean(v['exact']):.3f}")
    agree = np.mean([c == o for _, c, o, _ in picks])
    big = [(c == o) for _, c, o, d in picks if abs(d) >= 0.5]
    print(f"critic agrees with the oracle on {agree:.2%}; where the gap is ≥ 0.5 dB: "
          f"{np.mean(big) if big else float('nan'):.2%} of {len(big)}")
    print(f"critic picks no-steer on {sum(c == 'nosteer' for _, c, _, _ in picks)}")


if __name__ == "__main__":
    main()
