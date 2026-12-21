"""Train the stacked-letter finder and export ``textnet_stack.npz``.

    python -m training.textnet.train_stack --train DIR[,DIR] --val DIR --out W.npz [--epochs 30]

Use ``make_data --profile stacked`` for the training and validation sets.
At ``stacked.STACK_H`` rows, each detector cell has a Gaussian target for
the letter centre. Cells near a centre also have targets for the distances
to all four edges in units of ``stacked.REG`` pixels. Horizontal text counts
as background.
"""
# ruff: noqa: E402 -- the thread caps must be set before NumPy and torch load
from __future__ import annotations

import os

# Evaluation reads on the GPU; keep NumPy and torch off the CPU's other cores.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from open_sstv.ml import runtime as rt
from open_sstv.ml import stacked as st
from open_sstv.ml import textnet as tn
from training.textnet import gpu
from training.textnet.model import Detector, export

S = tn.DET_STRIDE
CROP = 224


def items(dirs: list[str]) -> list[tuple[Path, dict]]:
    out = []
    for d in (Path(x).expanduser() for x in dirs):
        for j in sorted(d.glob("*.json")):
            info = json.loads(j.read_text())
            png = j.with_suffix(".png")
            if "rows" in info and png.exists():
                out.append((png, info))
    return out


def scaled(path: Path) -> tuple[np.ndarray, float]:
    img = Image.open(path).convert("RGB")
    k = st.STACK_H / img.height
    return np.asarray(img.resize((max(S, round(img.width * k)), st.STACK_H), Image.BILINEAR)), k


def target(info: dict, k: float, shape: tuple[int, int]) -> np.ndarray:
    """``(6, h, w)``: centre heat, four edge distances, and where they count."""
    h, w = -(-shape[0] // S), -(-shape[1] // S)
    cy = (np.arange(h) + 0.5) * S
    cx = (np.arange(w) + 0.5) * S
    out = np.zeros((6, h, w), np.float32)
    for t in info["text"]:
        for x0, y0, x1, y1 in t.get("letters", ()):
            x0, y0, x1, y1 = x0 * k, y0 * k, x1 * k, y1 * k
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            sx, sy = max(0.6 * S, (x1 - x0) / 5), max(0.6 * S, (y1 - y0) / 5)
            d2 = (cy[:, None] - my) ** 2 / (2 * sy ** 2) + (cx[None] - mx) ** 2 / (2 * sx ** 2)
            g = np.exp(-d2)
            i, j = int(np.abs(cy - my).argmin()), int(np.abs(cx - mx).argmin())
            g[i, j] = 1.0  # the cell nearest the centre is the letter's peak
            out[0] = np.maximum(out[0], g)
            near = (g > 0.3) & (g >= out[5])  # the nearest letter claims a cell
            out[1][near] = ((cx[None] - x0) / st.REG * np.ones_like(g))[near]
            out[2][near] = ((cy[:, None] - y0) / st.REG * np.ones_like(g))[near]
            out[3][near] = ((x1 - cx[None]) / st.REG * np.ones_like(g))[near]
            out[4][near] = ((y1 - cy[:, None]) / st.REG * np.ones_like(g))[near]
            out[5][near] = g[near]
    out[5] = (out[5] > 0).astype(np.float32)
    return out


def valid_rows(info: dict, k: float, h: int) -> np.ndarray:
    top, bottom = info["rows"]
    cy = (np.arange(h) + 0.5) * S
    return ((cy >= top * k) & (cy < bottom * k)).astype(np.float32)


class Pictures(Dataset):
    def __init__(self, its, train: bool) -> None:
        self.its, self.train = its, train

    def __len__(self) -> int:
        return len(self.its)

    def __getitem__(self, i):
        path, info = self.its[i]
        img, k = scaled(path)
        tg = target(info, k, img.shape[:2])
        rows = valid_rows(info, k, tg.shape[1])[:, None].repeat(tg.shape[2], 1)
        x = tn._planes(img)
        if self.train:
            h, w = img.shape[:2]
            y0 = random.randrange(0, max(1, (h - CROP) // S + 1)) * S
            x0 = random.randrange(0, max(1, (w - CROP) // S + 1)) * S
            x = x[:, y0:y0 + CROP, x0:x0 + CROP]
            tg = tg[:, y0 // S:(y0 + CROP) // S, x0 // S:(x0 + CROP) // S]
            rows = rows[y0 // S:(y0 + CROP) // S, x0 // S:(x0 + CROP) // S]
            if random.random() < 0.5:  # columns sit at either edge
                x, tg, rows = x[:, :, ::-1], tg[:, :, ::-1], rows[:, ::-1]
                tg = tg.copy()
                tg[[1, 3]] = tg[[3, 1]]
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(tg)),
                torch.from_numpy(np.ascontiguousarray(rows)))


def loss_fn(y: torch.Tensor, tg: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Penalty-reduced focal loss on the centres (CenterNet) plus L1 on the edges."""
    p = torch.sigmoid(y[:, 0]).clamp(1e-4, 1 - 1e-4)
    heat = tg[:, 0]
    pos = (heat > 0.95).float()
    neg = (1 - pos) * (1 - heat) ** 4
    fl = -(pos * (1 - p) ** 2 * torch.log(p) + neg * p ** 2 * torch.log(1 - p)) * rows
    n_pos = (pos * rows).sum().clamp(min=1)
    m = tg[:, 5] * rows
    l1 = (torch.abs(y[:, 1:5] - tg[:, 1:5]).sum(1) * m).sum() / m.sum().clamp(min=1)
    return fl.sum() / n_pos + l1


def parity(model, path) -> float:
    """Max abs difference between torch and ``stacked.stack_maps`` on a random picture."""
    g = np.random.default_rng(0)
    rgb = g.integers(0, 256, (st.STACK_H, 300, 3), dtype=np.uint8)
    got, _ = st.stack_maps(rt.load(path), rgb)
    model = model.eval().cpu()
    with torch.no_grad():
        want = model(torch.from_numpy(tn._planes(rgb))[None])[0].numpy()
    want[0] = 1 / (1 + np.exp(-want[0]))
    return float(np.abs(got - want).max())


def _calls_right(text: str, want: str) -> bool:
    return text.replace(" ", "") == want.replace(" ", "")


def torch_maps(model, rgb: np.ndarray, dev: str) -> tuple[np.ndarray, float]:
    """``stacked.stack_maps`` with the model on the GPU."""
    small = np.asarray(Image.fromarray(rgb).resize(
        (max(S, round(rgb.shape[1] * st.STACK_H / rgb.shape[0])), st.STACK_H), Image.BILINEAR))
    model.eval()
    with torch.no_grad():
        y = model(torch.from_numpy(tn._planes(small))[None].to(dev))[0].float().cpu().numpy()
    y[0] = 1 / (1 + np.exp(-y[0]))
    return y, st.STACK_H / rgb.shape[0]


def evaluate(model, its, rec, dev: str = "cuda", n: int = 300) -> dict:
    """Stacked items read right / wrong (confident), and confident reads off any stacked item."""
    right = wrong = found = tot = stray = 0
    for path, info in its[:n]:
        img = np.asarray(Image.open(path).convert("RGB"))
        top, bottom = info["rows"]
        want = [t for t in info["text"]
                if t.get("letters") and t["box"][1] >= top and t["box"][3] <= bottom]
        tot += len(want)
        maps, k = torch_maps(model, img, dev)
        reads = [r for col in st.columns(st.letters(maps, k, img.shape[:2]))
                 if (r := st.read_column(img, col, rec)) is not None]
        for r in reads:
            hit = [t for t in want if st._iou(r.box, t["box"]) >= 0.3]
            if hit:
                found += 1
                if r.confident:
                    if _calls_right(r.text, hit[0]["text"].replace("Ø", "0")):
                        right += 1
                    else:
                        wrong += 1
            elif r.confident:
                stray += 1
    return {"items": tot, "found": found, "right": right, "wrong": wrong, "stray": stray}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0)
    tr, va = items(a.train.split(",")), items(a.val.split(","))
    print(f"train {len(tr)} pictures, val {len(va)}", flush=True)
    dev = "cuda"
    torch.set_num_threads(2)
    gpu.install()  # the recognizers read on the GPU too
    model = Detector(n_in=4, n_out=5).to(dev)
    tl = DataLoader(Pictures(tr, True), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    persistent_workers=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl),
                                                pct_start=0.1)
    rec = tn.load_weights()[1]
    best = (-1e9, None)
    for ep in range(a.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, tg, rows in tl:
            loss = loss_fn(model(x.to(dev)), tg.to(dev), rows.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        if ep % 3 == 2 or ep == a.epochs - 1:
            r = evaluate(model, va, rec, dev)
            score = r["right"] + 0.1 * r["found"] - 3 * (r["wrong"] + r["stray"])
            print(f"ep {ep:2d} loss {tot / nb:.4f} val {r} {time.time() - t0:.0f}s", flush=True)
            if score > best[0]:
                best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()})
        else:
            print(f"ep {ep:2d} loss {tot / nb:.4f} {time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(best[1])
    export(model, a.out, {"model": "textnet_stack", "reg": st.REG, "stack_h": st.STACK_H})
    print(f"parity {parity(model, a.out):.2e}", flush=True)
    model.to(dev)
    print(f"final val (all): {evaluate(model.to(dev), va, rec, dev, n=len(va))}", flush=True)


if __name__ == "__main__":
    main()
