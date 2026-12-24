"""Fit ``textnet.LINE_WEIGHTS``, which turn a line's three reads into a probability.

    python -m training.textnet.fit_confidence DIR [DIR ...] [--errors edges_errors.npy]

Read generated validation lines from each dataset folder with the shipped
models, using boxes shifted by measured edge errors. Fit a logistic model of
whether each reading is exactly right and print its weights. Run it again
after the readers change.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.optimize import minimize

from open_sstv.ml import textnet as tn
from open_sstv.ml.audio_planes import AudioPlanes
from training.textnet import data, gpu
from training.textnet.eval_real import _clean


def _bare(text: str) -> str:
    return _clean(text).replace(" ", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--errors", help="box errors saved by train_edges")
    ap.add_argument("--lines", type=int, default=3600)
    a = ap.parse_args()
    gpu.install()
    _, rec = tn.load_weights()
    errors = np.load(a.errors) if a.errors else np.zeros((1, 4))
    lines = data.patches(a.dirs)
    rng = np.random.default_rng(0)
    order = [i for i in rng.permutation(len(lines["texts"])) if lines["audio"][i] is not None]
    found, right = [], []
    for i in order[: a.lines]:
        x0, y0, x1, y1 = lines["boxes"][i]
        e = errors[rng.integers(len(errors))] * (y1 - y0)
        box = tuple(round(float(v)) for v in (x0 + e[0], y0 + e[1], x1 + e[2], y1 + e[3]))
        rgb, audio = lines["patches"][i], AudioPlanes.from_bytes(lines["audio"][i])
        read = tn.read_line(rgb, box, rec, audio=audio)
        if read is None or len(_bare(read.text)) < tn.MIN_CONFIDENT_CHARS:
            continue
        found.append(tn.line_evidence(rgb, read, rec, audio))
        right.append(_bare(read.text) == _bare(lines["texts"][i]))
    x, y = np.array(found), np.where(right, 1.0, -1.0)

    def loss(w: np.ndarray) -> float:
        return np.logaddexp(0, -y * (x @ w)).mean() + 1e-3 * (w[:-1] ** 2).sum()

    w = minimize(loss, np.zeros(x.shape[1])).x
    print(f"{len(y)} lines, {np.mean(right):.2f} right")
    print("LINE_WEIGHTS =", tuple(w.round(3).tolist()))


if __name__ == "__main__":
    main()
