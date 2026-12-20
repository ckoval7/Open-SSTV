"""Reading callsigns while a picture is still coming in, on the card corpus.

    python -m training.textnet.live_study [--margin PX] [--audio]

Each card picture is cut after the first quarter, half and three quarters
of its rows, as live receive has it, and read without its audio (a
picture being received has no audio planes yet). Reads whose box comes
within ``--margin`` rows of the cut are dropped: their line may be only
partly painted. Prints, for each cut, confident callsigns right / wrong
on lines wholly above the cut, and wrong calls read on lines the cut
crosses (``straddle``), which the margin has to keep out.
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image

from open_sstv.ml import textnet as tn
from training.textnet import eval_real as er
from training.textnet import gpu
from training.textnet.prior_study import _calls, _items, _read


def _score(labels: list[dict], reads: list[tn.TextRead]) -> tuple[int, int]:
    ok = bad = 0
    for lab in labels:
        best = max(reads, key=lambda r: er._iou(r.box, lab["box"]), default=None)
        if best is None or er._iou(best.box, lab["box"]) < 0.3 or not best.confident:
            continue
        want, got = _calls(er._clean(lab["text"])), _calls(er._clean(best.text))
        ok, bad = ok + len(want & got), bad + len(got - want)
    return ok, bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--audio", action="store_true", help="read the whole pictures with audio too")
    a = ap.parse_args()
    gpu.install()
    weights = tn.load_weights()
    cuts = (0.25, 0.5, 0.75, 1.0)
    above = {f: np.zeros(2, int) for f in cuts}
    straddle = {f: np.zeros(2, int) for f in cuts}
    loose = {f: 0 for f in cuts}  # confident calls on boxes matching no label
    full_audio = np.zeros(2, int)
    same = {f: np.zeros(2, int) for f in cuts}  # those lines, read on the whole picture
    for it in _items():
        rgb = np.asarray(Image.open(it["path"]).convert("RGB"))
        labels = [lab for lab in it["labels"] if lab["certain"]]
        if a.audio:
            full_audio += _score(labels, _read(it, weights))
        whole = tn.read_text(rgb, weights)
        for f in cuts:
            rows = int(rgb.shape[0] * f)
            reads = tn.read_text(np.ascontiguousarray(rgb[:rows]), weights)
            if f < 1.0:
                reads = [r for r in reads if r.box[3] <= rows - a.margin]
            inside = [lab for lab in labels if lab["box"][3] <= rows]
            cut = [lab for lab in labels if lab["box"][1] < rows < lab["box"][3]]
            above[f] += _score(inside, reads)
            same[f] += _score(inside, whole)
            straddle[f] += _score(cut, reads)
            for r in reads:
                if r.confident and _calls(er._clean(r.text)) and max(
                        (er._iou(r.box, lab["box"]) for lab in it["labels"]), default=0) < 0.3:
                    loose[f] += len(_calls(er._clean(r.text)))
    for f in cuts:
        print(f"cut {f:.2f}: above {above[f][0]} / {above[f][1]}, "
              f"straddle wrong {straddle[f][1]} (right {straddle[f][0]}), "
              f"calls on unlabelled boxes {loose[f]}; "
              f"same lines read whole {same[f][0]} / {same[f][1]}")
    if a.audio:
        print(f"whole picture with audio: {full_audio[0]} / {full_audio[1]}")


if __name__ == "__main__":
    main()
