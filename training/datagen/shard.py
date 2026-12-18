"""Write a fixed shard of generated samples, and report generator throughput.

Each sample is ``<seed>.npz`` (rx as int16, clean picture, line starts) plus
``<seed>.json`` (text items and meta). Seeds in a shard never overlap the
range the training loop draws from (training uses seeds ≥ 10_000_000).

    python -m training.datagen.shard OUT_DIR --start 0 --count 500 [--jobs 30]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _write(args: tuple[int, str]) -> tuple[int, float, float]:
    from training.datagen.sample import make_sample

    seed, out = args
    t = time.time()
    d = make_sample(seed)
    rx = np.clip(d["rx"] * 32767.0, -32768, 32767).astype(np.int16)
    ls = d["line_starts"] if d["line_starts"] is not None else np.zeros(0)
    extra = {k: (d[k] if d[k] is not None else np.zeros(0))
             for k in ("line_starts_centroid", "line_starts_dominant")}
    np.savez_compressed(Path(out) / f"{seed}.npz", rx=rx, clean=d["clean"], line_starts=ls, **extra)
    (Path(out) / f"{seed}.json").write_text(json.dumps(
        {"text": d["text"], "content_has_text": d["content_has_text"], "meta": d["meta"], "fs": d["fs"]},
        default=float))
    return seed, time.time() - t, rx.size / d["fs"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=30)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cpu, audio = 0.0, 0.0
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (_, dt, secs) in enumerate(ex.map(_write, [(s, a.out) for s in range(a.start, a.start + a.count)]), 1):
            cpu += dt
            audio += secs
            if i % 50 == 0 or i == a.count:
                wall = time.time() - t0
                print(f"{i}/{a.count}: {i / wall:.2f} samples/s wall, {cpu / i:.2f} s CPU each, "
                      f"{audio / 3600:.2f} h audio", flush=True)


if __name__ == "__main__":
    main()
