"""How far likely callsigns can steer text reading, on the card corpus.

    python -m training.textnet.prior_study log N [--with-card] [--near]
    python -m training.textnet.prior_study voting SEED [--count 2]

``log`` reads every card recording with ``likely_calls`` (a logbook): N
random callsigns, with the card's own calls added (``--with-card``) or
not. ``--near`` uses every one-substitution neighbour of the card's calls
instead: a log full of calls a character from the one on the picture,
the worst case for a prior.

``voting`` reads the recordings one after another in a shuffled order,
each with the calls read confidently before it as ``recent_calls`` (as
the app's heard list: a call counts after ``--count`` pictures, and calls
a prior vouched for are not counted).

Both print confident callsigns right / wrong as the app shows them
(``TextRead.confident``). Results, 19 Dec 2026 (no priors: 311 / 28):

- log, 2,000 random + card calls: 614 / 28; without the card's: 311 / 28
- log, near (1,365 neighbours, no card calls): 311 / 94. Letting log calls
  fix an unsure character as well gave 657 / 18 with the card's calls
  but 290 / 184 here, so only recent calls fix.
- voting: 633 / 61 and 624 / 69 counting a call at once; 627 / 42 and
  617 / 56 once read on two pictures (``--count 2``, what the app does).
"""

from __future__ import annotations

import argparse
import random

import numpy as np
from PIL import Image

from open_sstv.core import callsign
from open_sstv.ml import textnet as tn
from open_sstv.ml.audio_planes import AudioPlanes
from training.datagen.text import callsign as random_call
from training.textnet import eval_real as er
from training.textnet import gpu

CARD = ["AE0BE", "K1FRA", "KA0RG", "KD0YTE", "N9XYZ/P", "VA3RTG", "VE2JCW"]
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def _calls(text: str) -> set[str]:
    return {t.text for t in callsign.tokens(text) if t.kind == "call"}


def _items() -> list[dict]:
    return [it for it in er._items() if it["set"] == "card" and it["path"].exists()]


def _read(it: dict, weights, **calls) -> list[tn.TextRead]:
    rgb = np.asarray(Image.open(it["path"]).convert("RGB"))
    ap = er._aud_path(it["path"])
    audio = AudioPlanes.from_bytes(np.load(ap)) if ap.exists() else None
    return tn.read_text(rgb, weights, audio=audio, **calls)


def _score(it: dict, reads: list[tn.TextRead]) -> tuple[int, int]:
    ok = bad = 0
    for lab in it["labels"]:
        if not lab["certain"]:
            continue
        best = max(reads, key=lambda r: er._iou(r.box, lab["box"]), default=None)
        if best is None or er._iou(best.box, lab["box"]) < 0.3 or not best.confident:
            continue
        want, got = _calls(er._clean(lab["text"])), _calls(er._clean(best.text))
        ok, bad = ok + len(want & got), bad + len(got - want)
    return ok, bad


def log(n: int, with_card: bool, near: bool) -> None:
    rng = random.Random(0)
    if near:
        prior = {c[:i] + a + c[i + 1:] for c in CARD for i in range(len(c)) if c[i] != "/"
                 for a in ALPHABET if a != c[i]} - set(CARD)
    else:
        prior = set()
        while len(prior) < n:
            c = random_call(rng)
            if c not in CARD:
                prior.add(c)
    likely = sorted(prior) + (CARD if with_card else [])
    weights = tn.load_weights()
    tot = np.zeros(2, int)
    for it in _items():
        tot += _score(it, _read(it, weights, likely_calls=likely))
    print(f"log of {len(likely)}: confident calls right / wrong {tot[0]} / {tot[1]}")


def voting(seed: int, count: int) -> None:
    its = _items()
    random.Random(seed).shuffle(its)
    weights = tn.load_weights()
    heard: list[str] = []
    seen: dict[str, int] = {}
    tot = np.zeros(2, int)
    for it in its:
        reads = _read(it, weights, recent_calls=[c for c in heard if seen[c] >= count])
        tot += _score(it, reads)
        for r in reads:
            if r.confident and r.prior_match is None:
                for c in _calls(r.text):
                    seen[c] = seen.get(c, 0) + 1
                    if c in heard:
                        heard.remove(c)
                    heard.insert(0, c)
        for c in heard[50:]:
            seen.pop(c, None)
        del heard[50:]
    print(f"voting, order {seed}: confident calls right / wrong {tot[0]} / {tot[1]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("log")
    p.add_argument("n", type=int)
    p.add_argument("--with-card", action="store_true")
    p.add_argument("--near", action="store_true")
    p = sub.add_parser("voting")
    p.add_argument("seed", type=int)
    p.add_argument("--count", type=int, default=2)
    a = ap.parse_args()
    gpu.install()
    if a.cmd == "log":
        log(a.n, a.with_card, a.near)
    else:
        voting(a.seed, a.count)


if __name__ == "__main__":
    main()
