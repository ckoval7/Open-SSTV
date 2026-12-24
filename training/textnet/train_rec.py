"""Train the TextNet recognizer (CRNN + CTC) and export its weights.

    python -m training.textnet.train_rec --train DIR[,DIR] --val DIR --out W.npz [--epochs 30]

For pictures generated with ``make_data --profile stacked``, use ``--stacked``
to train on strips of upright letters (``textnet_stackrec.npz``). Use
``--vertical`` for whole columns rotated with the top letter on the left
(``textnet_stackdown.npz``).
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from open_sstv.core import callsign
from open_sstv.ml import textnet as tn
from open_sstv.ml.audio_planes import AudioPlanes
from training.textnet import data, synth
from training.textnet.model import Recognizer, export, parity, widen_input


class Lines(Dataset):
    """Real lines first, then ``n_synth`` synthetic ones (``synth.synth_line``), new each epoch."""

    def __init__(self, d: dict, train: bool, n_synth: int = 0, n_in: int = 4,
                 drop_audio: float = 0.0, errors: np.ndarray | None = None,
                 drop_picture: float = 0.0) -> None:
        self.d, self.train, self.n_synth, self.errors = d, train, n_synth, errors
        self.n_in, self.drop_audio = n_in, drop_audio
        self.drop_picture = drop_picture  # 1.0 also applies when not training: a blind check
        self.n_real = len(d["texts"])

    def __len__(self) -> int:
        return self.n_real + self.n_synth

    def __getitem__(self, i):
        rng = np.random.default_rng() if self.train else None
        audio = None
        if i >= self.n_real:
            patch, box, text = synth.synth_line(random.Random())
        else:
            patch, box, text = self.d["patches"][i], self.d["boxes"][i], self.d["texts"][i]
            if self.n_in > 4 and self.d["audio"][i] is not None:
                audio = AudioPlanes.from_bytes(self.d["audio"][i])
        if audio is not None and self.train and rng.random() < self.drop_audio:
            audio = None  # so the model still reads pictures that come without audio
        x = tn.fit_crop(data.jitter_crop(patch, box, rng, audio, self.errors), self.n_in)
        if audio is not None and (self.drop_picture >= 1.0 or
                                  (self.train and rng.random() < self.drop_picture)):
            x[:4] = 0.0  # blind: the audio planes have to be enough
        return torch.from_numpy(x), torch.tensor(tn.encode_label(text), dtype=torch.long), i


class ByWidth(Sampler):
    """Batches of similar aspect ratio, so little of each batch is padding."""

    def __init__(self, d: dict, batch: int, shuffle: bool, n_synth: int = 0) -> None:
        key = np.array([p.shape[1] / max(1, p.shape[0]) for p in d["patches"]])
        # Synthetic lines are unknown until drawn: give them keys like the real ones.
        self.key = np.concatenate([key, np.random.default_rng(0).choice(key, n_synth)])
        self.batch, self.shuffle = batch, shuffle

    def __iter__(self):
        key = self.key * (np.random.uniform(0.9, 1.1, self.key.size) if self.shuffle else 1)
        order = np.argsort(key)
        batches = [order[i:i + self.batch] for i in range(0, order.size, self.batch)]
        if self.shuffle:
            np.random.shuffle(batches)
        yield from (b.tolist() for b in batches)

    def __len__(self) -> int:
        return (self.key.size + self.batch - 1) // self.batch


def collate(items):
    w = max(x.shape[-1] for x, _, _ in items)
    xs = torch.zeros(len(items), items[0][0].shape[0], tn.CROP_H, w)
    for k, (x, _, _) in enumerate(items):
        xs[k, :, :, : x.shape[-1]] = x
    in_len = torch.tensor([x.shape[-1] // tn.REC_STRIDE for x, _, _ in items])
    tgt = torch.cat([y for _, y, _ in items])
    tgt_len = torch.tensor([len(y) for _, y, _ in items])
    return xs, in_len, tgt, tgt_len, [i for _, _, i in items]


def cer(a: str, b: str) -> int:
    """Edit distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _norm(s: str) -> str:
    return " ".join(s.upper().split())


def calls_in(s: str) -> set[str]:
    return {t.text for t in callsign.tokens(s) if t.kind == "call"}


def evaluate(model, loader, d: dict, dev, beam: bool = False) -> dict:
    model.eval()
    errs = chars = exact = n = 0
    c_hit = c_tot = c_false = 0
    by_snr: dict[str, list[int]] = {}
    with torch.no_grad():
        for xs, in_len, _, _, idx in loader:
            lp = model(xs.to(dev)).float().cpu().numpy()
            for k, i in enumerate(idx):
                row = lp[k, : int(in_len[k])]
                got = tn.rerank(tn.beam_search(row))[0] if beam else tn.greedy(row).strip()
                want = _norm(d["texts"][i])
                e = cer(callsign.normalize(got), callsign.normalize(want))
                errs += e
                chars += len(want)
                ok = callsign.normalize(got) == callsign.normalize(want)
                exact += ok
                n += 1
                wc, gc = calls_in(want), calls_in(got)
                c_tot += len(wc)
                c_hit += len(wc & gc)
                c_false += len(gc - wc)
                band = "<0" if d["snr"][i] < 0 else "0-10" if d["snr"][i] < 10 else "10+"
                by_snr.setdefault(band, [0, 0])
                by_snr[band][0] += ok
                by_snr[band][1] += 1
    return {"cer": errs / max(1, chars), "exact": exact / max(1, n), "call_recall": c_hit / max(1, c_tot),
            "call_false": c_false, "n": n,
            "exact_by_snr": {k: round(v[0] / v[1], 3) for k, v in sorted(by_snr.items())}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--synth", type=int, default=0, help="synthetic lines per epoch")
    ap.add_argument("--init", help="start from these torch weights (.pt)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--audio", action="store_true", help="audio planes as extra input (``ml.audio_planes``)")
    ap.add_argument("--drop-audio", type=float, default=0.2, help="share of audio lines trained without it")
    ap.add_argument("--drop-picture", type=float, default=0.0,
                    help="share of audio lines trained blind, the picture's planes zeroed")
    ap.add_argument("--box-errors", help="the finder's box errors (``train_edges``'s ``_errors.npy``)")
    ap.add_argument("--stacked", action="store_true",
                    help="train on stacked-letter strips (``data.stack_strips``)")
    ap.add_argument("--vertical", action="store_true",
                    help="train on whole stacked columns turned sideways (``data.column_crops``)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.vertical:
        tr = data.column_crops(a.train.split(","))
        va = data.column_crops(a.val.split(","))
    elif a.stacked:
        tr = data.stack_strips(a.train.split(","))
        va = data.stack_strips(a.val.split(","), copies=1)
    else:
        tr = data.patches(a.train.split(","))
        va = data.patches(a.val.split(","))
    print(f"train {len(tr['texts'])} lines, val {len(va['texts'])}", flush=True)
    dev = "cuda"
    n_in = tn.REC_IN_AUDIO if a.audio else 4
    model = Recognizer(n_in=n_in).to(dev)
    if a.init:
        model.load_state_dict(widen_input(torch.load(a.init), n_in))
    errors = np.load(a.box_errors) if a.box_errors else None
    tl = DataLoader(Lines(tr, True, a.synth, n_in, a.drop_audio, errors, a.drop_picture), batch_sampler=ByWidth(tr, a.batch, True, a.synth), collate_fn=collate,
                    num_workers=a.workers, persistent_workers=True)
    vl = DataLoader(Lines(va, False, 0, n_in), batch_sampler=ByWidth(va, 128, False), collate_fn=collate,
                    num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl), pct_start=0.1)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    best = (np.inf, None)
    for ep in range(a.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for xs, in_len, tgt, tgt_len, _ in tl:
            lp = model(xs.to(dev, non_blocking=True))
            loss = ctc(lp.transpose(0, 1), tgt.to(dev), in_len.to(dev), tgt_len.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        m = evaluate(model, vl, va, dev)
        print(f"ep {ep:2d} loss {tot / nb:.3f} val cer {m['cer']:.4f} exact {m['exact']:.3f} "
              f"calls {m['call_recall']:.3f} ({m['call_false']} false) {m['exact_by_snr']} "
              f"{time.time() - t0:.0f}s", flush=True)
        if m["cer"] < best[0]:
            best = (m["cer"], {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    m = evaluate(model, vl, va, dev, beam=True)
    print(f"best (beam + grammar): {m}", flush=True)
    if a.audio:
        for name, d_in, drop in (("no audio", 4, 0.0), ("blind", n_in, 1.0)):
            ds = Lines(va, False, 0, n_in, drop_picture=drop)
            if d_in == 4:
                ds.d = {**va, "audio": [None] * len(va["texts"])}
            dl = DataLoader(ds, batch_sampler=ByWidth(va, 128, False), collate_fn=collate, num_workers=4)
            print(f"{name}: {evaluate(model, dl, va, dev)}", flush=True)
    torch.save(model.state_dict(), str(a.out).replace(".npz", ".pt"))
    export(model, a.out, {"val_cer": round(m["cer"], 4), "val_exact": round(m["exact"], 4)})
    print(f"parity {parity(model, a.out):.2e}")


if __name__ == "__main__":
    main()
