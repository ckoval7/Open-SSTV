"""How well do the readers do on the audio alone? Labelled boxes, on-air set.

    python -m training.textnet.blind_study [--split dev] [--rec R.npz,...]

Reads every certain line that has audio planes three times: with the picture
and its audio, with the picture alone, and with the picture's planes zeroed
("blind"). The line timing still comes from the decoder's sync tracking.
"""
from __future__ import annotations

import argparse

import numpy as np

from open_sstv.core import callsign
from open_sstv.ml import runtime as rt
from open_sstv.ml import textnet as tn
from training.textnet import gpu, onair_set
from training.textnet.eval_real import _clean, _edit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--rec", help="recognizers to average (default: the shipped ones)")
    a = ap.parse_args()
    gpu.install()
    rec = tuple(rt.load(f) for f in a.rec.split(",")) if a.rec else tn.load_weights()[1]
    crop_line = tn.crop_line

    def blind(img, box, audio=None):
        x = crop_line(img, box, audio)
        x[:4] = 0.0
        return x

    def calls(s: str) -> set[str]:
        return {t.text for t in callsign.tokens(s) if t.kind == "call"}

    rows: dict[str, list] = {"both": [], "picture": [], "blind": []}
    for _, rgb, audio, items in onair_set.pictures(a.split):
        if audio is None:
            continue
        for it in items:
            if not it["certain"] or it["stacked"]:
                continue
            want, box = _clean(it["text"]), tuple(it["box"])
            for name in rows:
                tn.crop_line = blind if name == "blind" else crop_line
                r = tn.read_line(rgb, box, rec, audio=None if name == "picture" else audio)
                rows[name].append((want, _clean(r.text) if r else ""))
    tn.crop_line = crop_line
    for name, rs in rows.items():
        right = sum(len(calls(w) & calls(g)) for w, g in rs)
        wrong = sum(len(calls(g) - calls(w)) for w, g in rs)
        cer = sum(_edit(g, w) for w, g in rs) / max(1, sum(len(w) for w, _ in rs))
        exact = np.mean([w == g for w, g in rs])
        print(f"{name:8s} lines {len(rs)} exact {exact:.3f} cer {cer:.3f} "
              f"calls {right}/{sum(len(calls(w)) for w, _ in rs)} wrong {wrong}")


if __name__ == "__main__":
    main()
