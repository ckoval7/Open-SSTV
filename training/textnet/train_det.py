"""Train the TextNet detector (text heatmap at 1/4 resolution) and export ``textnet_det.npz``.

    python -m training.textnet.train_det --train DIR[,DIR] --val DIR --out W.npz [--epochs 20]

Pictures whose background may hold unlabelled text (memes, the text
photos) are left out: the detector would learn that text is background.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from functools import cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from open_sstv.ml import textnet as tn
from training.textnet import data
from training.textnet.model import Detector, export, load_npz, parity

S = tn.DET_STRIDE
CROP = 256


@cache
def _content_has_text(seed: int) -> bool:
    """Replays the generator's first draws for older files that lack the flag."""
    from hfchannel import sstv as hfsstv

    from training.datagen.content import base_image
    from training.datagen.sample import MODE_WEIGHTS

    rng = random.Random(seed)
    mode = rng.choices(list(MODE_WEIGHTS), weights=list(MODE_WEIGHTS.values()))[0]
    return base_image(hfsstv.get_mode(mode).size, rng)[1]


def items(dirs: list[str]) -> list[tuple[Path, dict]]:
    out = []
    for d in (Path(x).expanduser() for x in dirs):
        cache = d / "det_index.txt"
        n_json = len(list(d.glob("*.json")))
        idx = json.loads(cache.read_text()) if cache.exists() else {}
        if idx.get("n_json") != n_json:
            keep = []
            for stem, info in data._samples(d):
                cht = info.get("content_has_text")
                if cht is None:
                    cht = _content_has_text(int(stem))
                if not cht:
                    keep.append([stem, {k: info[k] for k in ("text", "rows", "snr_db")}])
            idx = {"n_json": n_json, "keep": keep}
            cache.write_text(json.dumps(idx))
        out += [(d / f"{s}.png", info) for s, info in idx["keep"]]
    return out


def target(info: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Text mask and loss weight per cell (rows the decode missed are ignored)."""
    h, w = -(-shape[0] // S), -(-shape[1] // S)
    cy = (np.arange(h) + 0.5) * S
    cx = (np.arange(w) + 0.5) * S
    mask = np.zeros((h, w), np.float32)
    for t in info["text"]:
        x0, y0, x1, y1 = t["box"]
        ys = (cy >= y0) & (cy < y1)
        xs = (cx >= x0) & (cx < x1)
        if not ys.any():  # text shorter than a cell: mark the nearest row
            ys = np.abs(cy - (y0 + y1) / 2) == np.abs(cy - (y0 + y1) / 2).min()
        mask[np.ix_(ys, xs)] = 1.0
    top, bottom = info["rows"]
    weight = ((cy >= top) & (cy < bottom)).astype(np.float32)[:, None].repeat(w, 1)
    return mask, weight


def planes(path: Path):
    """The picture's audio planes (``make_data --planes``), or None."""
    p = path.with_name(path.name[: -len(".png")] + ".det.npz")
    if not p.exists():
        return None
    from open_sstv.ml.audio_planes import AudioPlanes
    return AudioPlanes.from_bytes(np.load(p))


def net_input(path: Path, img: np.ndarray, n_in: int, audio: bool) -> np.ndarray:
    return tn.fit_crop(tn.det_input(img, planes(path) if audio else None), n_in)


class Pictures(Dataset):
    def __init__(self, its, train: bool, n_in: int = 4, drop_audio: float = 0.0,
                 drop_picture: float = 0.0) -> None:
        self.its, self.train, self.n_in, self.drop_audio = its, train, n_in, drop_audio
        self.drop_picture = drop_picture

    def __len__(self) -> int:
        return len(self.its)

    def __getitem__(self, i):
        path, info = self.its[i]
        img = np.asarray(Image.open(path).convert("RGB"))
        mask, weight = target(info, img.shape[:2])
        audio = self.n_in > 4 and not (self.train and random.random() < self.drop_audio)
        x_in = net_input(path, img, self.n_in, audio)
        if self.train:  # a random CROP × CROP window on the cell grid
            h, w = img.shape[:2]
            y = random.randrange(0, max(1, (h - CROP) // S + 1)) * S
            x = random.randrange(0, max(1, (w - CROP) // S + 1)) * S
            x_in = x_in[:, y:y + CROP, x:x + CROP]
            img = img[y:y + CROP, x:x + CROP]
            mask = mask[y // S:(y + CROP) // S, x // S:(x + CROP) // S]
            weight = weight[y // S:(y + CROP) // S, x // S:(x + CROP) // S]
            pad = [(0, CROP - img.shape[0]), (0, CROP - img.shape[1])]
            img = np.pad(img, pad + [(0, 0)])
            pic = tn._planes(img)  # the padding as the picture planes see black
            x_in = np.concatenate([pic, np.pad(x_in[4:], [(0, 0)] + pad)]) if self.n_in > 4 else pic
            mask = np.pad(mask, [(0, CROP // S - mask.shape[0]), (0, CROP // S - mask.shape[1])])
            weight = np.pad(weight, [(0, CROP // S - weight.shape[0]), (0, CROP // S - weight.shape[1])])
            if audio and x_in[-2:].any() and random.random() < self.drop_picture:
                x_in[:4] = 0.0  # blind: find the text from the audio planes
        return torch.from_numpy(np.ascontiguousarray(x_in)), torch.from_numpy(mask), torch.from_numpy(weight), i


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def evaluate(model, its, dev, n: int = 400, threshold: float = tn.DET_THRESHOLD,
             audio: bool = True, blind: bool = False) -> dict:
    """Box recall and precision at IoU 0.5 (GT boxes in decoded rows only), and cell F1."""
    model.eval()
    hit = tot = pred = good = 0
    tp = fp = fn = 0.0
    with torch.no_grad():
        for path, info in its[:n]:
            img = np.asarray(Image.open(path).convert("RGB"))
            x = net_input(path, img, model.d1.conv.in_channels, audio)
            if blind:
                x[:4] = 0.0
            p = torch.sigmoid(model(torch.from_numpy(x)[None].to(dev)))[0].cpu().numpy()
            mask, weight = target(info, img.shape[:2])
            pb = p > threshold
            tp += float((pb * mask * weight).sum())
            fp += float((pb * (1 - mask) * weight).sum())
            fn += float((~pb * mask * weight).sum())
            boxes = [b for b, _ in tn.boxes_from_map(p, img.shape[:2], threshold)]
            top, bottom = info["rows"]
            gts = [t["box"] for t in info["text"] if t["box"][1] >= top and t["box"][3] <= bottom]
            tot += len(gts)
            hit += sum(any(iou(g, b) >= 0.5 for b in boxes) for g in gts)
            pred += len(boxes)
            good += sum(any(iou(g, b) >= 0.5 for g in gts) for b in boxes)
    return {"recall": hit / max(1, tot), "precision": good / max(1, pred),
            "cell_f1": 2 * tp / max(1.0, 2 * tp + fp + fn)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--init", help="fine-tune these exported weights (.npz) instead of starting fresh")
    ap.add_argument("--audio", action="store_true", help="audio planes as extra input (``make_data --planes``)")
    ap.add_argument("--drop-audio", type=float, default=0.2, help="share of pictures trained without it")
    ap.add_argument("--drop-picture", type=float, default=0.0,
                    help="share of pictures with audio trained blind, their picture planes zeroed")
    a = ap.parse_args()
    torch.manual_seed(0)
    tr, va = items(a.train.split(",")), items(a.val.split(","))
    random.Random(0).shuffle(va)  # the per-epoch check reads the first 400: mix the val dirs
    print(f"train {len(tr)} pictures, val {len(va)}", flush=True)
    dev = "cuda"
    n_in = tn.DET_IN_AUDIO if a.audio else 4
    model = Detector(n_in=n_in)
    if a.init:
        load_npz(model, a.init)
    model = model.to(dev)
    tl = DataLoader(Pictures(tr, True, n_in, a.drop_audio, a.drop_picture), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    persistent_workers=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl), pct_start=0.1)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(2.0, device=dev))
    best = (-1.0, None)
    for ep in range(a.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, m, w, _ in tl:
            x, m, w = x.to(dev), m.to(dev), w.to(dev)
            loss = (bce(model(x), m) * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        r = evaluate(model, va, dev)
        f = 2 * r["recall"] * r["precision"] / max(1e-9, r["recall"] + r["precision"])
        print(f"ep {ep:2d} loss {tot / nb:.4f} val recall {r['recall']:.3f} precision {r['precision']:.3f} "
              f"cell F1 {r['cell_f1']:.3f} {time.time() - t0:.0f}s", flush=True)
        if f > best[0]:
            best = (f, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    for th in (0.3, 0.4, 0.5, 0.6):
        print(f"threshold {th}: {evaluate(model, va, dev, n=len(va), threshold=th)}", flush=True)
    if a.audio:
        print(f"without audio: {evaluate(model, va, dev, n=len(va), audio=False)}", flush=True)
        heard = [it for it in va if planes(it[0]) is not None]
        print(f"with audio, {len(heard)} pictures: {evaluate(model, heard, dev, n=len(heard))}", flush=True)
        print(f"blind: {evaluate(model, heard, dev, n=len(heard), blind=True)}", flush=True)
    export(model, a.out)
    print(f"parity {parity(model, a.out):.2e}")


if __name__ == "__main__":
    main()
