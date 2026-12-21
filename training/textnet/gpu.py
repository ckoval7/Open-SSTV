"""Run TextNet's forward passes on a GPU, for evaluation scripts.

The app runs TextNet in NumPy (``open_sstv.ml.textnet``). Scoring the
hold-outs that way keeps every CPU core busy, so evaluation scripts call
``install()`` first: it replaces ``textnet._fcn`` (finder and edges) and
``textnet.recognize_logits`` with PyTorch versions that read the same
shipped ``.npz`` weights (batch norm already folded in). Box finding and
beam search stay in NumPy. ``parity()`` checks the two agree.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from open_sstv.ml import runtime as rt
from open_sstv.ml import textnet as tn

_NUMPY = (tn.detect_map, tn.recognize_logits, tn._fcn)
# Keyed by id, with the weights kept alive: a freed object's id gets reused.
_cache: dict[int, tuple[rt.Weights, dict[str, torch.Tensor]]] = {}


def _t(w: rt.Weights, device: torch.device) -> dict[str, torch.Tensor]:
    got = _cache.get(id(w))
    if got is None:
        got = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device)
               for k, v in w.tensors.items()}
        _cache[id(w)] = (w, got)
        return got
    return got[1]


def _conv(t: dict, name: str, x: torch.Tensor, **kw) -> torch.Tensor:
    return F.conv2d(x, t[f"{name}.weight"], t[f"{name}.bias"], **kw)


def install(device: str = "cuda") -> torch.device:
    """Route TextNet's forward passes through PyTorch on ``device``; return the device."""
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    # Full float32: TF32 convolutions drift far enough to change readings.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    @torch.inference_mode()
    def recognize_logits(w: rt.Weights, crop: np.ndarray) -> np.ndarray:
        t = _t(w, dev)
        relu, mp = F.relu, F.max_pool2d
        crop = tn.fit_crop(crop, w["c1.weight"].shape[1])
        x = torch.from_numpy(np.ascontiguousarray(crop))[None].to(dev)
        x = mp(relu(_conv(t, "c1", x, padding=1)), 2)
        x = mp(relu(_conv(t, "c2", x, padding=1)), 2)
        x = relu(_conv(t, "c4", relu(_conv(t, "c3", x, padding=1)), padding=1))
        x = mp(x, (2, 1))
        x = mp(relu(_conv(t, "c5", x, padding=1)), (2, 1))
        seq = relu(_conv(t, "c6", x, padding=(0, 1)))[:, :, 0]
        for i, d in enumerate(w.meta["dilations"]):
            seq = seq + relu(F.conv1d(seq, t[f"t{i}.weight"], t[f"t{i}.bias"],
                                      padding=d, dilation=d))
        logits = F.linear(seq[0].T, t["out.weight"], t["out.bias"])
        return torch.log_softmax(logits, -1).float().cpu().numpy()

    @torch.inference_mode()
    def fcn(w: rt.Weights, x: np.ndarray) -> np.ndarray:
        t = _t(w, dev)
        relu = F.relu
        x = torch.from_numpy(np.ascontiguousarray(x))[None].to(dev)
        x = relu(_conv(t, "d1", x, stride=2, padding=1))
        x = relu(_conv(t, "d2", x, padding=1))
        x = relu(_conv(t, "d3", x, stride=2, padding=1))
        for i, d in enumerate(w.meta["dilations"]):
            x = x + relu(_conv(t, f"r{i}", x, padding=d, dilation=d))
        return _conv(t, "head", x)[0].float().cpu().numpy()

    tn._fcn, tn.recognize_logits = fcn, recognize_logits
    return dev


def uninstall() -> None:
    """Put the NumPy forward passes back."""
    tn.detect_map, tn.recognize_logits, tn._fcn = _NUMPY


def parity(seed: int = 0) -> float:
    """Largest absolute difference between NumPy and the installed passes on random input."""
    det, recs = tn.load_weights()  # type: ignore[misc]
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, (96, 160, 3), dtype=np.uint8)
    crop = tn.crop_line(rgb, (8, 20, 120, 44))
    fast = tn._fcn
    tn._fcn = _NUMPY[2]
    a = (tn.detect_map(det, rgb), _NUMPY[1](recs[0], crop))
    tn._fcn = fast
    b = (tn.detect_map(det, rgb), tn.recognize_logits(recs[0], crop))
    return float(max(np.abs(x - y).max() for x, y in zip(a, b, strict=True)))
