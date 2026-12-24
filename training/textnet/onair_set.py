"""Decode saved SSTV recordings and score text recognition against manual labels.

    python -m training.textnet.onair_set decode [--jobs 4]
    python -m training.textnet.onair_set score [--split dev|test|all] [--causes] [--rec R.npz,...]

Decode writes pictures and available audio planes under ``DERIVED/onair_text/decoded``.
Keep ``labels.json`` beside ``index.json`` in ``DERIVED/onair_text``. Reserve these
pictures for evaluation. Tune on ``dev`` and report final scores on ``test``.
The split uses the estimated sender or, if unknown, the picture key.

A certain line scores a match if the combined readings over its box contain
the transcription after normalization and space removal. Count each callsign
once per picture. A correct call needs a certain label. A call absent from
all labels counts as wrong.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from training.common import DERIVED, ONAIR, read_wav

OUT = DERIVED / "onair_text"
DECODED = OUT / "decoded"


def _decode(wav: str) -> list[dict]:
    from open_sstv.core.deep_search import deep_search

    done = DECODED / (Path(wav).stem + ".json")
    if done.exists():
        return json.loads(done.read_text())
    rows = []
    try:
        x, fs = read_wav(wav)
        for i, r in enumerate(deep_search(x, fs, denoise=True, steer=True, audio_planes=True)):
            name = f"{Path(wav).stem}__{i}"
            rgb = r.image if r.text_rgb is None else r.text_rgb  # what TextNet reads
            Image.fromarray(np.asarray(rgb)[..., :3]).save(DECODED / f"{name}.png")
            if r.audio is not None:
                np.savez_compressed(DECODED / f"{name}.aud.npz", **r.audio.to_bytes())
            rows.append({"id": name, "wav": Path(wav).name, "mode": str(getattr(r.mode, "value", r.mode)),
                         "lines": int(r.lines), "complete": bool(r.complete),
                         "snr_db": round(float(getattr(r, "snr_db", 0) or 0), 1)})
    except Exception as e:  # noqa: BLE001 - one bad file must not stop the batch
        rows = [{"wav": Path(wav).name, "error": repr(e)}]
    done.write_text(json.dumps(rows))
    return rows


def decode(jobs: int) -> None:
    DECODED.mkdir(parents=True, exist_ok=True)
    wavs = sorted(str(p) for p in ONAIR.glob("*.wav"))
    rows: list[dict] = []
    with ProcessPoolExecutor(jobs) as ex:
        for i, r in enumerate(ex.map(_decode, wavs), 1):
            rows += r
            if i % 20 == 0:
                print(f"{i}/{len(wavs)} {len(rows)} pictures", flush=True)
    (OUT / "index.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "pictures", sum("error" in r for r in rows), "errors")


def sender(items: list[dict]) -> str:
    """The sending station: the last call on the lowest line that has one ("" if none)."""
    from open_sstv.core import callsign

    best = (-1, "")
    for it in items:
        calls = [t.text for t in callsign.tokens(callsign.normalize(it["text"])) if t.kind == "call"]
        if calls and it["box"][3] > best[0]:
            best = (it["box"][3], calls[-1])
    return best[1]


def split_of(key: str, items: list[dict]) -> str:
    import hashlib

    return "dev" if hashlib.sha256((sender(items) or key).encode()).digest()[0] % 2 else "test"


def pictures(split: str = "all"):
    """``(id, rgb, audio, labels)`` for each labelled picture."""
    from open_sstv.ml.audio_planes import AudioPlanes

    labels = json.loads((OUT / "labels.json").read_text())["labels"]
    for key, items in labels.items():
        if split not in ("all", split_of(key, items)):
            continue
        rgb = np.asarray(Image.open(DECODED / f"{key}.png").convert("RGB"))
        aud = DECODED / f"{key}.aud.npz"
        yield key, rgb, AudioPlanes.from_bytes(np.load(aud)) if aud.exists() else None, items


def _cover(box, lab) -> float:
    """Share of the label ``lab`` inside ``box``."""
    w = min(box[2], lab[2]) - max(box[0], lab[0])
    h = min(box[3], lab[3]) - max(box[1], lab[1])
    return max(0, w) * max(0, h) / max(1, (lab[2] - lab[0]) * (lab[3] - lab[1]))


def _cause(rgb, audio, lab: dict, over: list, rec) -> str:
    from open_sstv.ml import textnet as tn
    from training.textnet.eval_real import _clean

    if not over:
        return "not found"
    b, m = max(over, key=lambda r: _cover(r.box, lab["box"])).box, lab["box"]
    h = m[3] - m[1]
    if not lab["stacked"]:
        if b[3] - b[1] > 1.6 * h and b[3] - b[1] > h + 10:
            return "box too tall (lines merged)"
        if b[3] - b[1] < 0.65 * h or min(b[2], m[2]) - max(b[0], m[0]) < 0.8 * (m[2] - m[0]):
            return "box cuts the line"
        r = tn.read_line(rgb, tuple(m), rec, audio=audio)
        if r is not None and _clean(lab["text"]).replace(" ", "") in _clean(r.text).replace(" ", ""):
            return "reads right in the labelled box"
    return "misread"


def score(split: str = "all", weights=None, causes: bool = False, **kw) -> tuple[dict, list]:
    from collections import Counter

    from open_sstv.core import callsign
    from open_sstv.ml import textnet as tn
    from training.textnet.eval_real import _clean

    def calls(text: str) -> set[str]:
        return {t.text for t in callsign.tokens(text) if t.kind == "call"}

    weights = weights or tn.load_weights()
    n = Counter()
    why: Counter = Counter()
    rows = []
    for key, rgb, audio, items in pictures(split):
        reads = tn.read_text(rgb, weights, audio=audio, **kw)
        n["pictures"] += 1
        sure_labels = set().union(*(calls(_clean(i["text"])) for i in items if i["certain"]))
        any_labels = set().union(*(calls(_clean(i["text"])) for i in items))
        for name, rs in (("confident", [r for r in reads if r.confident]), ("shown", [r for r in reads if r.shown])):
            got = set().union(*(calls(_clean(r.text)) for r in rs)) if rs else set()
            n[f"calls_{name}"] += len(got & sure_labels)
            n[f"wrong_calls_{name}"] += len(got - any_labels)
            rows += [(key, name, c) for c in sorted(got - any_labels)]
        n["calls"] += len(sure_labels)
        n["false_confident"] += sum(r.confident and all(_cover(r.box, i["box"]) < 0.2 for i in items) for r in reads)
        for it in items:
            if not it["certain"]:
                continue
            n["lines"] += 1
            over = sorted((r for r in reads if _cover(r.box, it["box"]) >= 0.3), key=lambda r: r.box[0])
            want = _clean(it["text"]).replace(" ", "")
            got = "".join(_clean(r.text) for r in over).replace(" ", "")
            if want in got:
                n["lines_read"] += 1
                n["lines_confident"] += all(r.confident for r in over)
                continue
            cause = _cause(rgb, audio, it, over, weights[1]) if causes else ""
            why[cause] += 1
            rows.append((key, "miss", it["text"], got, cause))
    out = dict(n)
    if causes:
        out["causes"] = dict(why.most_common())
    return out, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("decode")
    p.add_argument("--jobs", type=int, default=4)
    p = sub.add_parser("score")
    p.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    p.add_argument("--causes", action="store_true", help="sort the misses by cause")
    p.add_argument("--rec", help="recognizers to average, comma-separated (default: the shipped ones)")
    p.add_argument("--rows", action="store_true", help="print every miss and wrong call")
    a = ap.parse_args()
    if a.cmd == "decode":
        decode(a.jobs)
        return
    from open_sstv.ml import runtime as rt
    from open_sstv.ml import textnet as tn
    from training.textnet import gpu

    gpu.install()
    weights = tn.load_weights()
    if a.rec:
        weights = (weights[0], tuple(rt.load(f) for f in a.rec.split(",")))
    out, rows = score(a.split, weights, a.causes)
    for r in rows if a.rows else ():
        print(*r, sep=" | ")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
