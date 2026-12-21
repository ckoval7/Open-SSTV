"""TextNet in PyTorch, layer for layer as ``open_sstv.ml.textnet``.

Convolutions train with batch norm, which ``export`` folds into the
convolution, so the NumPy side sees plain convolutions.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from open_sstv.ml import runtime as rt
from open_sstv.ml import textnet as tn

REC_DILATIONS = (1, 2, 4)
DET_DILATIONS = (1, 2, 4, 8)


class ConvBN(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1, padding=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class Recognizer(nn.Module):
    def __init__(self, width: int = 192, n_in: int = 4) -> None:
        super().__init__()
        self.c1 = ConvBN(n_in, 32)
        self.c2 = ConvBN(32, 64)
        self.c3 = ConvBN(64, 96)
        self.c4 = ConvBN(96, 96)
        self.c5 = ConvBN(96, 128)
        self.c6 = ConvBN(128, width, (2, 3), padding=(0, 1))
        self.t = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in REC_DILATIONS)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(width, tn.N_CLASSES)

    def forward(self, x):
        """``x (B, n_in, 32, W)`` to log-probabilities ``(B, W/4, classes)``."""
        r, mp = torch.relu, nn.functional.max_pool2d
        x = mp(r(self.c1(x)), 2)
        x = mp(r(self.c2(x)), 2)
        x = r(self.c4(r(self.c3(x))))
        x = mp(x, (2, 1))
        x = mp(r(self.c5(x)), (2, 1))
        seq = r(self.c6(x))[:, :, 0]
        for conv in self.t:
            seq = seq + r(conv(self.drop(seq)))
        return torch.log_softmax(self.out(seq.transpose(1, 2)), -1)


class Detector(nn.Module):
    def __init__(self, width: int = 48, n_in: int = 4, n_out: int = 1) -> None:
        super().__init__()
        self.d1 = ConvBN(n_in, 24, stride=2)
        self.d2 = ConvBN(24, 32)
        self.d3 = ConvBN(32, width, stride=2)
        self.r = nn.ModuleList(ConvBN(width, width, padding=d, dilation=d) for d in DET_DILATIONS)
        self.head = nn.Conv2d(width, n_out, 1)

    def forward(self, x):
        """``x (B, n_in, H, W)`` to text logits ``(B, ceil(H/4), ceil(W/4))``
        (``(B, n_out, ...)`` for more than one output, as the stacked-letter model)."""
        r = torch.relu
        x = r(self.d3(r(self.d2(r(self.d1(x))))))
        for blk in self.r:
            x = x + r(blk(x))
        y = self.head(x)
        return y[:, 0] if y.shape[1] == 1 else y


def _fold(cb: ConvBN) -> tuple[np.ndarray, np.ndarray]:
    w = cb.conv.weight.detach().cpu().double()
    b = cb.conv.bias.detach().cpu().double()
    bn = cb.bn
    s = bn.weight.detach().cpu().double() / torch.sqrt(bn.running_var.detach().cpu().double() + bn.eps)
    w = w * s[:, None, None, None]
    b = (b - bn.running_mean.detach().cpu().double()) * s + bn.bias.detach().cpu().double()
    return w.numpy(), b.numpy()


def export(model: nn.Module, path, extra_meta: dict | None = None) -> None:
    tensors = {}
    for name, mod in model.named_modules():
        if isinstance(mod, ConvBN):
            w, b = _fold(mod)
            key = name.replace(".", "")  # t.0 -> t0, r.0 -> r0
            tensors[f"{key}.weight"], tensors[f"{key}.bias"] = w, b
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)) and not name.endswith(".conv"):
            key = name.replace(".", "")
            tensors[f"{key}.weight"] = mod.weight.detach().cpu().numpy()
            tensors[f"{key}.bias"] = mod.bias.detach().cpu().numpy()
    if isinstance(model, Recognizer):
        meta = {"model": "textnet_rec", "dilations": list(REC_DILATIONS), "charset": tn.CHARSET,
                "crop_h": tn.CROP_H}
    else:
        meta = {"model": "textnet_det", "dilations": list(DET_DILATIONS)}
    rt.save(path, tensors, {**meta, **(extra_meta or {})})


def parity(model: nn.Module, path, seed: int = 0) -> float:
    """Max abs difference between torch and NumPy outputs on random input."""
    g = np.random.default_rng(seed)
    w = rt.load(path)
    model = model.eval().cpu()
    with torch.no_grad():
        if isinstance(model, Recognizer):
            x = (g.random((model.c1.conv.in_channels, tn.CROP_H, 96)) - 0.5).astype(np.float32)
            got = tn.recognize_logits(w, x)
            want = model(torch.from_numpy(x)[None])[0].numpy()
        else:
            rgb = g.integers(0, 256, (61, 83, 3), dtype=np.uint8)
            audio = None
            if model.d1.conv.in_channels > 4:
                from open_sstv.ml.audio_planes import SUB, AudioPlanes
                audio = AudioPlanes((g.random((3, 61, 83 * SUB)) - 0.5).astype(np.float32),
                                    (g.random((6, 61, 83)) - 0.5).astype(np.float32), True)
            got = tn.detect_map(w, rgb, audio)
            x = tn.fit_crop(tn.det_input(rgb, audio), model.d1.conv.in_channels)
            want = torch.sigmoid(model(torch.from_numpy(x)[None]))[0].numpy()
    return float(np.abs(got - want).max())


def widen_input(state: dict, n_in: int) -> dict:
    """Recognizer weights ``state`` for ``n_in`` input channels: the new
    channels start at zero weight, so the model starts as it was."""
    w = state["c1.conv.weight"]
    if w.shape[1] >= n_in:
        return state
    pad = torch.zeros(w.shape[0], n_in - w.shape[1], *w.shape[2:], dtype=w.dtype, device=w.device)
    return {**state, "c1.conv.weight": torch.cat([w, pad], 1)}


def load_npz(model: nn.Module, path) -> None:
    """Load ``export`` weights back into ``model``: each ConvBN keeps the folded
    conv and an identity BatchNorm, so fine-tuning starts from the shipped model."""
    z = np.load(path)
    with torch.no_grad():
        for name, mod in model.named_modules():
            key = name.replace(".", "")
            if isinstance(mod, ConvBN):
                w = torch.from_numpy(z[f"{key}.weight"])
                if w.shape[1] < mod.conv.weight.shape[1]:  # new input channels start at zero
                    w = torch.cat([w, torch.zeros(w.shape[0], mod.conv.weight.shape[1] - w.shape[1],
                                                  *w.shape[2:], dtype=w.dtype)], 1)
                mod.conv.weight.copy_(w)
                mod.conv.bias.copy_(torch.from_numpy(z[f"{key}.bias"]))
                bn = mod.bn
                bn.weight.fill_(1.0), bn.bias.zero_(), bn.running_mean.zero_()
                bn.running_var.fill_(1.0 - bn.eps)
            elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)) and not name.endswith(".conv"):
                mod.weight.copy_(torch.from_numpy(z[f"{key}.weight"]))
                mod.bias.copy_(torch.from_numpy(z[f"{key}.bias"]))
