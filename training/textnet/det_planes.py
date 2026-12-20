"""Picture-aligned audio planes for the detector, from ``make_data --keep`` recordings.

    python -m training.textnet.det_planes DIR [DIR ...] [--jobs 24]

For each ``<seed>.full.npz`` next to a ``<seed>.png``, writes
``<seed>.det.npz``: the audio planes (``ml.audio_planes``, ``to_bytes``)
moved by the decode's ``dy`` onto the saved picture's rows, as
``make_data`` moves the picture. A few hundred kB each, against about
9 MB for the ``.full.npz`` (which keeps the PCM).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def _one(full: str) -> bool:
    from open_sstv.ml.audio_planes import AudioPlanes

    p = Path(full)
    stem = p.name[: -len(".full.npz")]
    png, out = p.with_name(f"{stem}.png"), p.with_name(f"{stem}.det.npz")
    if out.exists() or not png.exists():
        return False
    z = np.load(p)
    planes = AudioPlanes.from_bytes({"hi": z["hi"], "lo": z["lo"], "ycc": z["ycc"]})
    with Image.open(png) as im:
        w, h = im.size
    moved = planes.shifted(h, int(z["dy"]))
    if moved.lo.shape[2] != w:
        return False
    np.savez_compressed(out, **moved.to_bytes())
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    todo = [str(f) for d in a.dirs for f in sorted(Path(d).expanduser().glob("*.full.npz"))]
    with ProcessPoolExecutor(a.jobs) as ex:
        n = sum(ex.map(_one, todo, chunksize=16))
    print(f"{n} written of {len(todo)}")


if __name__ == "__main__":
    main()
