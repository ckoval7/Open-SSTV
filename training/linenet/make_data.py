"""Build LineNet training examples: features per line plus timing labels.

Each example is one generated transmission, decoded the way the app
decodes it: VIS, the line tracker, the restore demodulator and scan
planes. Features come from ``open_sstv.ml.linenet.line_features`` so they
match inference exactly. Labels:

- ``dt``: dominant-path line start minus the tracked start, in ms (NaN
  where the label is missing or outside LineNet's range);
- ``q``: log(1 + luma RMSE) of each line read at the dominant-path start,
  against the clean picture.

    python -m training.linenet.make_data OUT --start 20000000 --count 6000 [--jobs 22]
    python -m training.linenet.make_data OUT --from-shard DIR   # existing val shard
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FS = 48_000


def clean_line_luma(clean: np.ndarray, family: str, lines: int) -> np.ndarray:
    """Luma per decoded line of the clean picture (PD lines average two rows)."""
    c = clean.astype(np.float64)
    y = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
    if family == "pd":
        y = y[: 2 * (y.shape[0] // 2)].reshape(-1, 2, y.shape[1]).mean(1)
    return y[:lines]


def decoded_line_luma(family: str, planes: list[np.ndarray]) -> np.ndarray:
    if family == "rgb":
        r, g, b = planes
        return 0.299 * r + 0.587 * g + 0.114 * b
    if family == "pd":
        return 0.5 * (planes[0] + planes[3])
    return planes[0]


def build(x: np.ndarray, spec, clean: np.ndarray, dominant: np.ndarray) -> dict | None:
    from open_sstv.core.decoder import _line_grid
    from open_sstv.core.dsp_utils import sstv_bandpass
    from open_sstv.core.restore import _layout, _scan_planes, demodulate
    from open_sstv.core.vis import detect_vis_afc
    from open_sstv.ml import linenet

    f = sstv_bandpass(x, FS)
    vis = detect_vis_afc(f, FS)
    if vis is None:
        return None
    tr = np.asarray(_line_grid(spec, f, FS, vis.end, vis.offset_hz, refine=True), np.float64)
    n = min(tr.size, dominant.size)
    if n < 16:
        return None
    tr, dom = tr[:n], dominant[:n]
    family, scans = _layout(spec)
    snr, inst = demodulate(x, FS, spec, list(tr.astype(int)), vis.offset_hz, vis.snr_db)
    planes = [_scan_planes(inst, FS, tr, o, s, spec.width) for o, s in scans]
    env = linenet.envelope(x, FS)
    feats = linenet.line_features(inst, env, FS, spec, tr, family, planes, snr)

    dt = (dom - tr) / FS * 1000.0
    lo, hi = linenet.DT_MIN_MS, linenet.DT_MIN_MS + linenet.DT_STEP_MS * (linenet.DT_BINS - 1)
    dt[~np.isfinite(dt) | (dt < lo) | (dt > hi)] = np.nan
    ok = np.isfinite(dom)
    q = np.full(n, np.nan)
    if ok.any():
        dom_planes = [_scan_planes(inst, FS, np.where(ok, dom, tr), o, s, spec.width) for o, s in scans]
        dec = decoded_line_luma(family, dom_planes)
        ref = clean_line_luma(clean, family, n)
        m = min(dec.shape[0], ref.shape[0])
        w = min(dec.shape[1], ref.shape[1])
        rmse = np.sqrt(np.mean((np.clip(dec[:m, :w], 0, 255) - ref[:m, :w]) ** 2, axis=1))
        q[:m] = np.where(ok[:m], np.log1p(rmse), np.nan)
    return {
        "audio": feats.audio.astype(np.float16), "row": feats.row.astype(np.float16),
        "scalars": feats.scalars, "dt": dt.astype(np.float32), "q": q.astype(np.float32),
        "snr": np.float32(snr),
    }


def _gen(args: tuple[int, str]) -> tuple[int, float, bool]:
    from open_sstv.core.modes import MODE_TABLE, Mode
    from training.datagen.sample import make_sample

    seed, out = args
    t = time.time()
    d = make_sample(seed)
    ok = False
    if d["line_starts_dominant"] is not None:
        # Round-trip through int16 as the stored shards and WAVs do.
        x = np.clip(d["rx"] * 32767.0, -32768, 32767).astype(np.int16).astype(np.float64) / 32768.0
        ex = build(x, MODE_TABLE[Mode(d["meta"]["mode"])], d["clean"], d["line_starts_dominant"])
        if ex is not None:
            _save(Path(out), seed, ex, d["meta"])
            ok = True
    return seed, time.time() - t, ok


def _relabel(args: tuple[int, str]) -> tuple[int, float, bool]:
    """Replace an example's ``dt`` with the line-dominant label (``line_starts_dominant_line``).

    Re-runs the generator for the seed (it is deterministic) and the line
    tracker; the features are kept. The old label is kept as ``dt_sync``.
    """
    from open_sstv.core.decoder import _line_grid
    from open_sstv.core.dsp_utils import sstv_bandpass
    from open_sstv.core.modes import MODE_TABLE, Mode
    from open_sstv.core.vis import detect_vis_afc
    from open_sstv.ml import linenet
    from training.datagen.sample import make_sample

    seed, out = args
    t = time.time()
    path = Path(out) / f"{seed}.npz"
    z = dict(np.load(path))
    if "dt_sync" in z:
        return seed, 0.0, True
    d = make_sample(seed)
    x = np.clip(d["rx"] * 32767.0, -32768, 32767).astype(np.int16).astype(np.float64) / 32768.0
    spec = MODE_TABLE[Mode(d["meta"]["mode"])]
    f = sstv_bandpass(x, FS)
    vis = detect_vis_afc(f, FS)
    tr = np.asarray(_line_grid(spec, f, FS, vis.end, vis.offset_hz, refine=True), np.float64)
    n = z["dt"].shape[0]
    dom = d["line_starts_dominant_line"]
    tr, dom = tr[:n], dom[:n]
    old = z["dt"]
    check = (d["line_starts_dominant"][:n] - tr) / FS * 1000.0
    same = np.isfinite(old) & np.isfinite(check)
    if not np.allclose(old[same], check[same], atol=1e-3):
        return seed, time.time() - t, False  # generator drifted since the features were built
    dt = (dom - tr) / FS * 1000.0
    lo, hi = linenet.DT_MIN_MS, linenet.DT_MIN_MS + linenet.DT_STEP_MS * (linenet.DT_BINS - 1)
    dt[~np.isfinite(dt) | (dt < lo) | (dt > hi)] = np.nan
    z["dt_sync"], z["dt"] = old, dt.astype(np.float32)
    np.savez_compressed(path, **z)
    return seed, time.time() - t, True


def _relabel_shard(args: tuple[int, str, str]) -> tuple[int, float, bool]:
    """``_relabel`` for a fixed shard, rebuilding the label from its saved channel."""
    from open_sstv.core.decoder import _line_grid
    from open_sstv.core.dsp_utils import sstv_bandpass
    from open_sstv.core.modes import MODE_TABLE, Mode
    from open_sstv.core.vis import detect_vis_afc
    from open_sstv.ml import linenet
    from training.oracle_timing import _dom_line

    seed, shard, out = args
    t = time.time()
    path = Path(out) / f"{seed}.npz"
    if not path.exists():
        return seed, 0.0, False
    z = dict(np.load(path))
    if "dt_sync" in z:
        return seed, 0.0, True
    meta = json.loads((Path(shard) / f"{seed}.json").read_text())["meta"]
    src = np.load(Path(shard) / f"{seed}.npz")
    spec = MODE_TABLE[Mode(meta["mode"])]
    x = src["rx"].astype(np.float64) / 32768.0
    f = sstv_bandpass(x, FS)
    vis = detect_vis_afc(f, FS)
    tr = np.asarray(_line_grid(spec, f, FS, vis.end, vis.offset_hz, refine=True), np.float64)
    n = z["dt"].shape[0]
    tr, dom = tr[:n], _dom_line(meta, src, spec)[:n]
    dt = (dom - tr) / FS * 1000.0
    lo, hi = linenet.DT_MIN_MS, linenet.DT_MIN_MS + linenet.DT_STEP_MS * (linenet.DT_BINS - 1)
    dt[~np.isfinite(dt) | (dt < lo) | (dt > hi)] = np.nan
    z["dt_sync"], z["dt"] = z["dt"], dt.astype(np.float32)
    np.savez_compressed(path, **z)
    return seed, time.time() - t, True


def _from_shard(args: tuple[int, str, str]) -> tuple[int, float, bool]:
    from open_sstv.core.modes import MODE_TABLE, Mode

    seed, shard, out = args
    t = time.time()
    meta = json.loads((Path(shard) / f"{seed}.json").read_text())["meta"]
    z = np.load(Path(shard) / f"{seed}.npz")
    ok = False
    if z["line_starts_dominant"].size:
        x = z["rx"].astype(np.float64) / 32768.0
        ex = build(x, MODE_TABLE[Mode(meta["mode"])], z["clean"], z["line_starts_dominant"])
        if ex is not None:
            _save(Path(out), seed, ex, meta)
            ok = True
    return seed, time.time() - t, ok


def _save(out: Path, seed: int, ex: dict, meta: dict) -> None:
    info = {"seed": seed, "mode": meta["mode"], "snr_db": meta["snr_db"], "taps": meta["taps"],
            "glitches": len(meta["glitches"])}
    np.savez_compressed(out / f"{seed}.npz", info=np.array(json.dumps(info)), **ex)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=20_000_000)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--from-shard")
    ap.add_argument("--jobs", type=int, default=22)
    ap.add_argument("--relabel", action="store_true", help="swap in line-dominant labels in OUT")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.relabel and a.from_shard:
        seeds = sorted(int(p.stem) for p in out.glob("*.npz"))
        work, fn = [(s, a.from_shard, str(out)) for s in seeds], _relabel_shard
    elif a.relabel:
        seeds = sorted(int(p.stem) for p in out.glob("*.npz"))
        work, fn = [(s, str(out)) for s in seeds], _relabel
    elif a.from_shard:
        seeds = sorted(int(p.stem) for p in Path(a.from_shard).glob("*.npz"))
        work, fn = [(s, a.from_shard, str(out)) for s in seeds], _from_shard
    else:
        seeds = [s for s in range(a.start, a.start + a.count) if not (out / f"{s}.npz").exists()]
        work, fn = [(s, str(out)) for s in seeds], _gen
    t0, cpu, good = time.time(), 0.0, 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (_, dt, ok) in enumerate(ex.map(fn, work, chunksize=2), 1):
            cpu += dt
            good += ok
            if i % 100 == 0 or i == len(work):
                print(f"{i}/{len(work)} ({good} kept): {i / (time.time() - t0):.2f}/s, {cpu / i:.1f} s CPU each",
                      flush=True)


if __name__ == "__main__":
    main()
