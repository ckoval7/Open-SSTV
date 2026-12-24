"""Score TextNet on the hold-outs: the callsign-card corpus and the meme_sources captions.

    python -m training.textnet.eval_real decode [--jobs 4] [--audio]  # card WAVs -> PNGs (once)
    python -m training.textnet.eval_real score [--det D.npz] [--rec R.npz] [--json OUT] [--cpu]

Two readings per labelled line:

- **rec**: the recognizer on the labelled box (reading alone);
- **e2e**: the detector's boxes, each matched to a label at IoU ≥ 0.3,
  then read (finding and reading). Detected lines that match no label
  count as false reads on the card, where every line is labelled.

Text is compared after ``callsign.normalize`` and dropping characters
outside the recognizer's set (``!``, ``?``, ``$`` in a few captions).
Uncertain meme labels are only used for matching, never scored.

``decode --audio`` also writes each card's audio planes
(``ml.audio_planes``, ``<id>.aud.npz``); ``score`` passes them to the
reader when they are there. The memes are pictures only.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from open_sstv.core import callsign
from open_sstv.ml import runtime as rt
from open_sstv.ml import textnet as tn
from training.common import DATA, DERIVED

CARD = DERIVED / "text_corpus"
DECODED = CARD / "decoded"
MEME = DATA / "meme_sources"


def _aud_path(png: Path | str) -> Path:
    return Path(str(png)[: -len(".png")] + ".aud.npz")


def _decode(args: tuple[str, str, bool, bool]) -> str:
    from open_sstv.core.deep_search import deep_search
    from training.common import read_wav

    wav, out, steer, audio = args
    x, fs = read_wav(wav)
    imgs = deep_search(x, fs, denoise=True, steer=steer, audio_planes=audio)
    if imgs:
        best = max(imgs, key=lambda r: (r.complete, r.lines))
        rgb = best.image if best.text_rgb is None else best.text_rgb
        Image.fromarray(np.asarray(rgb)[..., :3]).save(out)
        if audio and best.audio is not None:
            np.savez_compressed(_aud_path(out), **best.audio.to_bytes())
    return out


def decode(jobs: int, steer: bool = True, audio: bool = False) -> None:
    m = json.loads((CARD / "manifest.json").read_text())
    out = DECODED if steer else CARD / "decoded_nosteer"
    out.mkdir(exist_ok=True)
    todo = [(str(CARD / e["wav"]), str(out / (e["id"].replace("/", "__") + ".png")), steer, audio)
            for e in m["entries"]]
    todo = [t for t in todo if not Path(t[1]).exists() or (audio and not _aud_path(t[1]).exists())]
    with ProcessPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(_decode, todo), 1):
            if i % 25 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def _clean(s: str) -> str:
    return callsign.normalize("".join(c for c in s.upper() if c in tn.CHARSET or c == "Ø"))


def _items() -> list[dict]:
    """Every scored picture: ``path``, ``labels`` (text, box, certain), ``set``, ``preset``."""
    out = []
    m = json.loads((CARD / "manifest.json").read_text())
    boxes = json.loads((CARD / "text_boxes.json").read_text())
    for e in m["entries"]:
        p = DECODED / (e["id"].replace("/", "__") + ".png")
        out.append({"path": p, "set": "card", "preset": e["preset"], "snr": e["snr"],
                    "labels": [{"text": b["text"], "box": b["box"], "certain": True} for b in boxes[e["mode"]]]})
    lab = json.loads((DERIVED / "text_labels.json").read_text())["labels"]
    for rel, v in lab.items():
        out.append({"path": MEME / rel, "set": "meme", "preset": "onair", "snr": None, "labels": v["items"]})
    return out


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(det: rt.Weights, rec: tuple[rt.Weights, ...]) -> tuple[dict, list]:
    rows = []
    for it in _items():
        if not it["path"].exists():
            continue
        rgb = np.asarray(Image.open(it["path"]).convert("RGB"))
        audio = None
        if _aud_path(it["path"]).exists():
            from open_sstv.ml.audio_planes import AudioPlanes

            audio = AudioPlanes.from_bytes(np.load(_aud_path(it["path"])))
        reads = tn.read_text(rgb, (det, rec), audio=audio)
        used = set()
        for lab in it["labels"]:
            best = max(range(len(reads)), key=lambda k: _iou(reads[k].box, lab["box"]), default=None)
            e2e, conf = "", 0.0
            if best is not None and _iou(reads[best].box, lab["box"]) >= 0.3:
                e2e, conf = reads[best].text, reads[best].confidence
                used.add(best)
            if not lab["certain"]:
                continue
            r = tn.read_line(rgb, tuple(lab["box"]), rec, audio=audio)
            rows.append({"set": it["set"], "preset": it["preset"], "want": _clean(lab["text"]),
                         "rec": _clean(r.text if r else ""), "e2e": _clean(e2e),
                         "e2e_conf": round(conf, 4)})
        if it["set"] == "card":
            spare = [r for k, r in enumerate(reads) if k not in used]
            rows.append({"set": "card_false", "preset": it["preset"], "n": len(spare),
                         "n_confident": sum(r.confident for r in spare)})
    return summarize(rows), rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for s in ("card", "meme"):
        rs = [r for r in rows if r["set"] == s]
        if not rs:
            continue
        res = {"lines": len(rs)}
        for k in ("rec", "e2e"):
            chars = sum(len(r["want"]) for r in rs)
            res[f"{k}_cer"] = round(sum(_edit(r[k], r["want"]) for r in rs) / max(1, chars), 4)
            res[f"{k}_exact"] = round(sum(r[k] == r["want"] for r in rs) / len(rs), 4)
            want_calls = [{t.text for t in callsign.tokens(r["want"]) if t.kind == "call"} for r in rs]
            got_calls = [{t.text for t in callsign.tokens(r[k]) if t.kind == "call"} for r in rs]
            n = sum(len(w) for w in want_calls)
            res[f"{k}_calls"] = round(sum(len(w & g) for w, g in zip(want_calls, got_calls, strict=True)) / max(1, n), 4)
            res[f"{k}_wrong_calls"] = sum(len(g - w) for w, g in zip(want_calls, got_calls, strict=True))
        # the reads the app would present as text (confidence >= CONFIDENT)
        sure = [r for r in rs if r.get("e2e_conf", 0) >= tn.CONFIDENT]
        res["e2e_confident"] = round(len(sure) / len(rs), 4)
        res["e2e_confident_exact"] = round(np.mean([r["e2e"] == r["want"] for r in sure]), 4) if sure else None
        want_calls = [{t.text for t in callsign.tokens(r["want"]) if t.kind == "call"} for r in sure]
        got_calls = [{t.text for t in callsign.tokens(r["e2e"]) if t.kind == "call"} for r in sure]
        res["e2e_confident_calls"] = sum(len(w & g) for w, g in zip(want_calls, got_calls, strict=True))
        res["e2e_confident_wrong_calls"] = sum(len(g - w) for w, g in zip(want_calls, got_calls, strict=True))
        if s == "card":
            res["by_preset_e2e_exact"] = {
                p: round(np.mean([r["e2e"] == r["want"] for r in rs if r["preset"] == p]), 3)
                for p in sorted({r["preset"] for r in rs})}
            res["false_reads"] = sum(r["n"] for r in rows if r["set"] == "card_false")
            res["false_reads_confident"] = sum(r.get("n_confident", 0) for r in rows
                                               if r["set"] == "card_false")
        out[s] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("decode")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--no-steer", action="store_true", help="decode without LineNet (critic study)")
    p.add_argument("--audio", action="store_true", help="also write the audio planes")
    p = sub.add_parser("score")
    p.add_argument("--det", default=str(rt.WEIGHTS_DIR / tn.DET_FILE))
    p.add_argument("--rec", default=",".join(str(rt.WEIGHTS_DIR / f) for f in tn.REC_FILES),
                   help="one recognizer, or a comma list to average")
    p.add_argument("--json")
    p.add_argument("--cpu", action="store_true", help="NumPy forward passes (default: the GPU)")
    a = ap.parse_args()
    if a.cmd == "decode":
        decode(a.jobs, not a.no_steer, a.audio)
        return
    if not a.cpu:
        from training.textnet import gpu  # noqa: PLC0415

        gpu.install()
    summary, rows = score(rt.load(a.det), tuple(rt.load(f) for f in a.rec.split(",")))
    print(json.dumps(summary, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
