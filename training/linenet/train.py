"""Train LineNet on ``make_data`` examples (GPU if available) and export to NumPy.

    python -m training.linenet.train --train DIR --val DIR --out src/open_sstv/ml/weights/linenet.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from open_sstv.ml import linenet as ln
from training.linenet.model import LineNet, export, parity

MAXL = 256


def load_dir(d: Path, limit: int | None = None) -> dict:
    files = sorted(d.glob("*.npz"))[:limit]
    n = len(files)
    out = {
        "audio": np.zeros((n, MAXL, 4, ln.WIN_T), np.float16),
        "row": np.zeros((n, MAXL, 4, ln.ROW_W), np.float16),
        "scalars": np.zeros((n, MAXL, ln.N_SCALARS), np.float32),
        "dt": np.full((n, MAXL), np.nan, np.float32),
        "q": np.full((n, MAXL), np.nan, np.float32),
        "mask": np.zeros((n, MAXL), bool),
    }
    info = []
    for i, f in enumerate(files):
        z = np.load(f)
        L = min(MAXL, z["dt"].shape[0])
        for k in ("audio", "row", "scalars", "dt", "q"):
            out[k][i, :L] = z[k][:L]
        out["mask"][i, :L] = True
        info.append(json.loads(str(z["info"])))
    out["info"] = info
    return out


def to_dev(data: dict, dev) -> dict:
    return {k: torch.from_numpy(v).to(dev) for k, v in data.items() if k != "info"}


def soft_target(dt: torch.Tensor, sigma_bins: float = 1.0) -> torch.Tensor:
    centres = torch.as_tensor(ln.dt_centres_ms(), dtype=torch.float32, device=dt.device)
    z = (dt[..., None] - centres) / (sigma_bins * ln.DT_STEP_MS)
    p = torch.exp(-0.5 * z * z)
    return p / p.sum(-1, keepdim=True)


ABLATE: set[str] = set()


def batch_loss(model, d, idx, train: bool):
    audio = d["audio"][idx].float()
    row = d["row"][idx].float()
    if "row" in ABLATE:
        row = torch.zeros_like(row)
    if "audio" in ABLATE:
        audio = torch.zeros_like(audio)
    if train:  # gain and offset jitter on the envelope channels
        audio[:, :, 1::2] += 0.3 * torch.randn(audio.shape[0], 1, 1, 1, device=audio.device)
    logits, q = model(audio, row, d["scalars"][idx], d["mask"][idx])
    dt, qt, m = d["dt"][idx], d["q"][idx], d["mask"][idx]
    has_dt = m & torch.isfinite(dt)
    tgt = soft_target(torch.nan_to_num(dt))
    ce = -(tgt * F.log_softmax(logits, -1)).sum(-1)
    l_dt = ce[has_dt].mean()
    has_q = m & torch.isfinite(qt)
    l_q = F.smooth_l1_loss(q[has_q], qt[has_q]) if has_q.any() else logits.new_zeros(())
    return l_dt + 0.1 * l_q, logits, q


@torch.no_grad()
def evaluate(model, d, bs=32) -> dict:
    model.eval()
    n = d["mask"].shape[0]
    pred, conf = [], []
    for s in range(0, n, bs):
        idx = torch.arange(s, min(n, s + bs), device=d["mask"].device)
        _, logits, _ = batch_loss(model, d, idx, False)
        p, c = ln.decode_dt(logits.reshape(-1, ln.DT_BINS).double().cpu().numpy())
        pred.append(p.reshape(len(idx), -1))
        conf.append(c.reshape(len(idx), -1))
    pred, conf = np.concatenate(pred), np.concatenate(conf)
    dt = d["dt"].cpu().numpy()
    m = d["mask"].cpu().numpy() & np.isfinite(dt)
    err_net, err_zero = np.abs(pred - dt)[m], np.abs(dt)[m]
    big = m & (np.abs(dt) > 0.3)
    model.train()
    return {
        "mae_net": float(err_net.mean()), "mae_zero": float(err_zero.mean()),
        "within_0.25_net": float((err_net < 0.25).mean()), "within_0.25_zero": float((err_zero < 0.25).mean()),
        "big_within_0.25_net": float((np.abs(pred - dt)[big] < 0.25).mean()),
        "worse_by_0.25": float(((np.abs(pred - dt) > np.abs(dt) + 0.25)[m]).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ablate", default="", help="comma list of inputs to zero: audio,row")
    a = ap.parse_args()
    ABLATE.update(x for x in a.ablate.split(",") if x)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    t0 = time.time()
    tr = to_dev(load_dir(Path(a.train), a.limit), dev)
    va = to_dev(load_dir(Path(a.val)), dev)
    print(f"loaded {tr['mask'].shape[0]} train / {va['mask'].shape[0]} val images in {time.time() - t0:.0f} s", flush=True)
    model = LineNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    n = tr["mask"].shape[0]
    steps = a.epochs * (n // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    best, step = None, 0
    for ep in range(a.epochs):
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for s in range(0, n - a.bs + 1, a.bs):
            loss, _, _ = batch_loss(model, tr, perm[s:s + a.bs], True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        ev = evaluate(model, va)
        print(f"ep {ep:2d} loss {tot / (n // a.bs):.4f} " + " ".join(f"{k} {v:.3f}" for k, v in ev.items()), flush=True)
        if best is None or ev["mae_net"] < best[0]:
            best = (ev["mae_net"], {k: v.detach().clone() for k, v in model.state_dict().items()}, ev)
    model.load_state_dict(best[1])
    model = model.cpu()
    export(model, a.out, {"val": best[2], "train_images": n})
    print("best", best[2], "parity", parity(model, a.out))


if __name__ == "__main__":
    main()
