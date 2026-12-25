"""Train a detector to estimate the four edges of each line of lettering.

    python -m training.textnet.train_edges --train DIR[,DIR] --val DIR[,DIR] --out textnet_edges.npz

By default, training starts with the finder's weights and a new output layer.
Targets are distances from cell centres to the glyph box in units of
``textnet.EDGE_UNIT`` pixels. The glyph box excludes shadows and outlines.

The command above also saves offsets from labelled boxes in
``textnet_edges_errors.npy`` for ``train_rec --box-errors``.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from open_sstv.ml import runtime as rt
from open_sstv.ml import textnet as tn
from training.textnet.model import Detector, export
from training.textnet.train_det import items, planes

S = tn.DET_STRIDE
U = tn.EDGE_UNIT
CROP = 256
PAD = 4  # pixels around a line that still count: finder regions spill over
HALF_P = 0.3  # share of pictures at half scale, as the big-text pass sees them


def target(boxes: list, h: int, w: int) -> np.ndarray:
    """``(5, h, w)``: distances to the four edges, and each cell's weight (0 off text)."""
    cy, cx = (np.arange(h) + 0.5) * S, (np.arange(w) + 0.5) * S
    out = np.zeros((5, h, w), np.float32)
    for x0, y0, x1, y1 in boxes:
        ys = np.flatnonzero((cy >= y0 - PAD) & (cy < y1 + PAD))
        xs = np.flatnonzero((cx >= x0 - PAD) & (cx < x1 + PAD))
        if not len(ys) or not len(xs):
            continue
        ix = np.ix_(ys, xs)
        lim = tn.EDGE_REACH
        out[0][ix] = np.minimum(cx[xs] - x0, lim)[None] / U
        out[1][ix] = (cy[ys] - y0)[:, None] / U
        out[2][ix] = np.minimum(x1 - cx[xs], lim)[None] / U
        out[3][ix] = (y1 - cy[ys])[:, None] / U
        out[4][ix] = 16.0 / max(8.0, y1 - y0)  # an edge error counts relative to the height
    return out


class Pictures(Dataset):
    def __init__(self, its, n_in: int = 4, drop_audio: float = 0.0, drop_picture: float = 0.0) -> None:
        self.its, self.n_in = its, n_in
        self.drop_audio, self.drop_picture = drop_audio, drop_picture

    def __len__(self) -> int:
        return len(self.its)

    def __getitem__(self, i):
        path, info = self.its[i]
        img = np.asarray(Image.open(path).convert("RGB"))
        boxes = np.array([t["box"] for t in info["text"]], np.float32).reshape(-1, 4)
        top, bottom = info["rows"]
        audio = planes(path) if self.n_in > 4 and random.random() >= self.drop_audio else None
        if random.random() < HALF_P:
            hh, hw = img.shape[0] // 2, img.shape[1] // 2
            img = np.round(img[:hh * 2, :hw * 2].reshape(hh, 2, hw, 2, 3).mean((1, 3))).astype(np.uint8)
            boxes, top, bottom = boxes / 2, top / 2, bottom / 2
            audio = audio.half() if audio is not None else None
        boxes = [b for b in boxes if b[1] >= top and b[3] <= bottom and b[3] - b[1] >= 5]
        h, w = img.shape[:2]
        y, x = random.randint(0, max(0, h - CROP)), random.randint(0, max(0, w - CROP))
        aud_in = tn.fit_crop(tn.det_input(img, audio), self.n_in)[4:, y:y + CROP, x:x + CROP]
        img = img[y:y + CROP, x:x + CROP]
        pad = [(0, CROP - img.shape[0]), (0, CROP - img.shape[1])]
        x_in = np.concatenate([tn._planes(np.pad(img, pad + [(0, 0)])), np.pad(aud_in, [(0, 0)] + pad)])
        if audio is not None and random.random() < self.drop_picture:
            x_in[:4] = 0.0  # blind: measure the lines from the audio planes
        bx = [(a - x, b - y, c - x, d - y) for a, b, c, d in boxes]
        return torch.from_numpy(x_in), torch.from_numpy(target(bx, CROP // S, CROP // S))


def loss_fn(y: torch.Tensor, tg: torch.Tensor) -> torch.Tensor:
    m = tg[:, 4]
    near = (tg[:, [0, 2]] < tn.EDGE_REACH / U).float() * 0.9 + 0.1  # mostly the line's ends
    v = torch.abs(y[:, [1, 3]] - tg[:, [1, 3]]).sum(1) + (torch.abs(y[:, [0, 2]] - tg[:, [0, 2]]) * near).sum(1)
    return (v * m).sum() / m.sum().clamp(min=1)


def evaluate(model, det, its, dev, n: int = 500, blind: bool = False) -> dict:
    """Edge errors, in shares of the text height, on the finder's own boxes: before and after.
    ``blind`` hides the picture from the edge model (not the finder)."""
    from training.textnet.train_det import iou

    model.eval()
    old, new = [], []
    for path, info in its[:n]:
        img = np.asarray(Image.open(path).convert("RGB"))
        audio = planes(path)
        if blind and audio is None:
            continue
        prob = tn.detect_map(det, img, audio)
        x = tn.fit_crop(tn.det_input(img, audio), model.d1.conv.in_channels)
        if blind:
            x[:4] = 0.0
        with torch.inference_mode():
            m = model(torch.from_numpy(x)[None].to(dev))[0].cpu().numpy()
        for b, _ in tn.boxes_from_map(prob, img.shape[:2]):
            g = max((t["box"] for t in info["text"]), key=lambda g: iou(g, b), default=None)
            if g is None or iou(g, b) < 0.4:
                continue
            r = tn.refine_box(b, prob, m, img.shape[:2])
            h = max(1, g[3] - g[1])
            old.append([(b[k] - g[k]) / h for k in range(4)])
            new.append([(r[k] - g[k]) / h for k in range(4)])
    f = lambda a: [round(float(v), 3) for v in np.abs(np.array(a)).mean(0)]  # noqa: E731
    bias = [round(float(v), 3) for v in np.median(np.array(new), 0)]
    return {"n": len(new), "finder": f(old), "refined": f(new), "bias": bias}


def residuals(edges_path: str, det_path: str, its, n: int) -> np.ndarray:
    """What the finder with these edges gets wrong: its boxes minus the labels, in
    shares of the text height, ``(k, 4)``. ``train_rec --box-errors`` trains on them."""
    from training.textnet.train_det import iou

    det, edges = rt.load(det_path), rt.load(edges_path)
    out = []
    for path, info in its[:n]:
        img = np.asarray(Image.open(path).convert("RGB"))
        audio = planes(path)
        prob, reach = tn.detect_map(det, img, audio), tn.edge_maps(edges, img, audio)
        for b, _ in tn.lines_from_maps(prob, reach, img.shape[:2]):
            g = max((t["box"] for t in info["text"]), key=lambda g: iou(g, b), default=None)
            if g is not None and iou(g, b) >= 0.4:
                e = (np.array(b) - g) / max(1, g[3] - g[1])
                if np.abs(e).max() <= 0.6:  # beyond that letters are missing or foreign: not this line
                    out.append(e)
    return np.array(out, np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=str(rt.WEIGHTS_DIR / tn.DET_FILE), help="start from this finder's layers")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--audio", action="store_true", help="audio planes as extra input (``make_data --planes``)")
    ap.add_argument("--drop-audio", type=float, default=0.2, help="share of pictures trained without it")
    ap.add_argument("--drop-picture", type=float, default=0.0,
                    help="share of pictures with audio trained blind, their picture planes zeroed")
    a = ap.parse_args()
    from training.textnet import gpu

    torch.manual_seed(0)
    dev = gpu.install()
    tr, va = items(a.train.split(",")), items(a.val.split(","))
    random.Random(0).shuffle(va)
    print(f"train {len(tr)} pictures, val {len(va)}", flush=True)
    det = rt.load(a.init)
    n_in = tn.DET_IN_AUDIO if a.audio else 4
    model = Detector(n_in=n_in, n_out=4)
    head = {k: v.clone() for k, v in model.head.state_dict().items()}
    from training.textnet.model import load_npz

    load_npz(model, a.init)  # copies the one-output head too; put a fresh one back
    model.head.load_state_dict(head)
    model = model.to(dev)
    tl = DataLoader(Pictures(tr, n_in, a.drop_audio, a.drop_picture), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    persistent_workers=a.workers > 0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl), pct_start=0.1)
    best = 1e9
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, tg in tl:
            loss = loss_fn(model(x.to(dev)), tg.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
        r = evaluate(model, det, va, dev)
        print(f"ep {ep:2d} loss {tot / len(tl):.4f} {r} {time.time() - t0:.0f}s", flush=True)
        if sum(r["refined"]) < best:
            best = sum(r["refined"])
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            export(model, a.out, {"model": "textnet_edges"})
    if a.audio:
        load_npz(model, a.out)
        print(f"best, blind: {evaluate(model.to(dev), det, va, dev, blind=True)}", flush=True)
    err = residuals(a.out, a.init, tr[:: max(1, len(tr) // 2000)], 2000)
    np.save(str(a.out).replace(".npz", "_errors.npy"), err)
    print(f"{len(err)} box errors, median {np.median(err, 0).round(3)}, spread {err.std(0).round(3)}")


if __name__ == "__main__":
    main()
