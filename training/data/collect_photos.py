"""Copy local pictures into the training photo pool.

Walks the given roots for JPEG/PNG/WebP, skips small images, app assets and
SSTV decodes, removes duplicates, downsizes to at most 1600 px and writes
JPEGs to ``$OPEN_SSTV_DATA/photos/local/<tag>/``. Folders that are mostly
screenshots or downloads are tagged ``text`` because their images often carry
text nobody labelled.

    python -m training.data.collect_photos ROOT [ROOT ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageOps

from training.common import DATA

OUT = DATA / "photos" / "local"
EXT = {".jpg", ".jpeg", ".png", ".webp"}
SKIP = re.compile(r"(open_sstv|open-sstv|sstv-data|/AppData/|site-packages|node_modules|\.venv|"
                  r"/\.git/|/icons?/|thumbnail|/Temp/)", re.I)
TEXTY = re.compile(r"(screenshot|downloads|documents|desktop|anydesk|scan)", re.I)
MIN_SIDE = 256


def _one(path: str) -> dict | None:
    try:
        with Image.open(path) as im:
            if min(im.size) < MIN_SIDE:
                return None
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1600, 1600))
            h = hashlib.sha1(im.resize((16, 16)).tobytes()).hexdigest()[:16]
            tag = "text" if TEXTY.search(path) else "photo"
            dst = OUT / tag / f"{h}.jpg"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, quality=92)
            return {"src": path, "dst": str(dst.relative_to(DATA)), "tag": tag, "size": im.size}
    except Exception:  # noqa: BLE001 - unreadable or odd files are skipped
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    files = []
    for root in a.roots:
        for dp, dn, fn in os.walk(root):
            if SKIP.search(dp + "/"):
                dn[:] = []
                continue
            files += [os.path.join(dp, f) for f in fn if os.path.splitext(f)[1].lower() in EXT]
    print(f"{len(files)} candidate files")
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for r in ex.map(_one, files, chunksize=8) if r]
    seen, uniq = set(), []
    for r in rows:
        if r["dst"] not in seen:
            seen.add(r["dst"])
            uniq.append(r)
    (DATA / "photos" / "local_index.json").write_text(json.dumps(uniq, indent=1))
    by = {}
    for r in uniq:
        by[r["tag"]] = by.get(r["tag"], 0) + 1
    print(f"{len(uniq)} unique images kept: {by}")


if __name__ == "__main__":
    main()
