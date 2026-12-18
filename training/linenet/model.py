"""LineNet in PyTorch, layer for layer the same as ``open_sstv.ml.linenet.forward``."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from open_sstv.ml import linenet as ln
from open_sstv.ml import runtime as rt

DILATIONS = (1, 2, 4, 8)
WIDTH = 128


class LineNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a1 = nn.Conv1d(4, 32, 7, stride=2, padding=3)
        self.a2 = nn.Conv1d(32, 48, 5, stride=2, padding=2)
        self.a3 = nn.Conv1d(48, 64, 5, stride=2, padding=2)
        self.a_fc = nn.Linear(64 * ln.WIN_T // 8, 128)
        self.r1 = nn.Conv1d(4, 24, 5, stride=2, padding=2)
        self.r2 = nn.Conv1d(24, 32, 5, stride=2, padding=2)
        self.r_fc = nn.Linear(32 * ln.ROW_W // 4, 64)
        self.mix = nn.Linear(128 + 64 + ln.N_SCALARS, WIDTH)
        self.t = nn.ModuleList(nn.Conv1d(WIDTH, WIDTH, 5, padding=2 * d, dilation=d) for d in DILATIONS)
        self.dt = nn.Linear(WIDTH, ln.DT_BINS)
        self.q = nn.Linear(WIDTH, 1)

    def forward(self, audio, row, scalars, mask):
        """``audio (B, L, 4, T)``, ``row (B, L, 4, W)``, ``scalars (B, L, S)``, ``mask (B, L)``."""
        b, n = mask.shape
        relu = torch.relu
        a = audio.reshape(b * n, *audio.shape[2:])
        a = relu(self.a3(relu(self.a2(relu(self.a1(a))))))
        a = relu(self.a_fc(a.flatten(1)))
        r = row.reshape(b * n, *row.shape[2:])
        r = relu(self.r2(relu(self.r1(r))))
        r = relu(self.r_fc(r.flatten(1)))
        h = torch.cat([a, r, scalars.reshape(b * n, -1)], 1)
        h = relu(self.mix(h)).reshape(b, n, -1)
        m = mask[..., None].to(h.dtype)
        seq = (h * m).transpose(1, 2)  # zero beyond each image, as NumPy's padding
        mt = m.transpose(1, 2)
        for conv in self.t:
            seq = (seq + relu(conv(seq))) * mt
        h = seq.transpose(1, 2)
        return self.dt(h), self.q(h)[..., 0]


def export(model: LineNet, path, extra_meta: dict | None = None) -> None:
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    tensors = {}
    for k, v in sd.items():
        if k.startswith("t."):
            i, rest = k[2:].split(".", 1)
            k = f"t{i}.{rest}"
        tensors[k] = v
    meta = {"model": "linenet", "dilations": list(DILATIONS), "dt_min_ms": ln.DT_MIN_MS,
            "dt_step_ms": ln.DT_STEP_MS, "dt_bins": ln.DT_BINS, **(extra_meta or {})}
    rt.save(path, tensors, meta)


def parity(model: LineNet, path, n_lines: int = 37, seed: int = 0) -> float:
    """Max abs difference between torch and NumPy logits on random input."""
    g = np.random.default_rng(seed)
    feats = ln.LineFeatures(
        g.standard_normal((n_lines, 4, ln.WIN_T)).astype(np.float32),
        g.standard_normal((n_lines, 4, ln.ROW_W)).astype(np.float32),
        g.standard_normal((n_lines, ln.N_SCALARS)).astype(np.float32),
    )
    w = rt.load(path)
    lo_np, q_np = ln.forward(w, feats)
    model = model.eval().cpu()
    with torch.no_grad():
        lo_t, q_t = model(torch.from_numpy(feats.audio)[None], torch.from_numpy(feats.row)[None],
                          torch.from_numpy(feats.scalars)[None], torch.ones(1, n_lines, dtype=torch.bool))
    return float(max(np.abs(lo_np - lo_t[0].numpy()).max(), np.abs(q_np - q_t[0].numpy()).max()))
