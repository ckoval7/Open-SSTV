"""Score FSK and CW ID reading on every hfchannel preset.

Each trial is the end of a real Martin M1 picture followed by an FSK ID
and a CW ID for a random callsign (CW at 15-30 WPM, 500-1200 Hz), at the
picture's power, through a preset channel. A control trial has the same
picture end and no ID; anything read there is a false ID.

    python -m training.eval_station_ids --trials 8 --json results.json
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from hfchannel.channel import active_power, apply_channel
from hfchannel.presets import preset, preset_names
from PIL import Image

from open_sstv.core.cw import make_cw
from open_sstv.core.encoder import encode
from open_sstv.core.fskid import make_fskid
from open_sstv.core.modes import Mode
from open_sstv.core.station_id import find_station_ids

FS = 16_000
SNRS = (-5.0, 0.0, 5.0, 10.0, 20.0)
_PIC: np.ndarray | None = None


def _picture_end() -> np.ndarray:
    global _PIC
    if _PIC is None:
        rng = np.random.default_rng(0)
        img = Image.fromarray(rng.integers(0, 256, (256, 320, 3), dtype=np.uint8))
        pcm = encode(img, Mode.MARTIN_M1, sample_rate=FS).astype(np.float64) / 32768
        _PIC = pcm[-6 * FS :]
    return _PIC


def _call(rng: random.Random) -> str:
    pre = rng.choice(["K", "W", "N", "VE", "G", "DL", "JA", "F", "EA", "VK", "KD", "AB", "M0"])
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    digit = "" if pre[-1].isdigit() else str(rng.randint(1, 9))
    return pre + digit + "".join(rng.choice(letters) for _ in range(rng.randint(2, 3)))


def trial(args: tuple[str, float, int]) -> dict:
    name, snr, seed = args
    rng = random.Random(f"{name}{snr}{seed}")
    pic = _picture_end()
    call = _call(rng)
    wpm, tone = rng.uniform(15, 30), rng.uniform(500, 1200)
    level = float(np.sqrt(np.mean(pic**2)) * np.sqrt(2))  # a sine at the picture's power
    cw = make_cw(f"DE {call}", wpm=wpm, tone_hz=tone, sample_rate=FS).astype(np.float64) / 32767
    tail = np.concatenate((np.zeros(FS // 2), level * make_fskid(call, FS) / 0.5,
                           np.zeros(FS // 2), level * cw / np.abs(cw).max(), np.zeros(3 * FS)))
    end = pic.size / FS
    out = {"preset": name, "snr": snr, "call": call}
    for kind, x in (("id", np.concatenate((pic, tail))),
                    ("none", np.concatenate((pic, np.zeros(tail.size))))):
        rx = apply_channel(x, FS, preset(name, snr), seed=seed, signal_power=active_power(pic, FS))
        ids = find_station_ids(rx, FS, after_s=end)
        out[kind] = [(s.kind, s.call, s.trusted) for s in ids]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--json")
    a = ap.parse_args()
    jobs = [(p, s, k) for p in preset_names() for s in SNRS for k in range(a.trials)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(trial, jobs, chunksize=4))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)

    def rate(rs: list[dict], kind: str) -> tuple[float, int]:
        """Share of trials with a right trusted ``kind`` ID, and wrong trusted ones."""
        right = sum(any(k == kind and c == r["call"] and t for k, c, t in r["id"]) for r in rs)
        wrong = sum(1 for r in rs for k, c, t in r["id"] if k == kind and c != r["call"] and t)
        return right / len(rs), wrong

    def hints(rs: list[dict]) -> tuple[int, int]:
        right = sum(1 for r in rs for _, c, t in r["id"] if not t and c == r["call"])
        wrong = sum(1 for r in rs for _, c, t in r["id"] if not t and c != r["call"])
        return right, wrong

    print(f"{'preset':22s} " + "  ".join(f"{s:>+5.0f} dB FSK/CW" for s in SNRS) + "  wrong  false")
    for p in preset_names():
        rs = [r for r in rows if r["preset"] == p]
        cells = []
        for s in SNRS:
            sel = [r for r in rs if r["snr"] == s]
            cells.append(f"{rate(sel, 'fsk')[0]:9.2f}/{rate(sel, 'cw')[0]:.2f}")
        wrong = rate(rs, "fsk")[1] + rate(rs, "cw")[1]
        false = sum(1 for r in rs for *_, t in r["none"] if t)
        print(f"{p:22s} " + "  ".join(cells) + f"  {wrong:5d}  {false:5d}")
    n = len(rows)
    print(f"trusted: FSK {rate(rows, 'fsk')[0]:.3f} (wrong {rate(rows, 'fsk')[1]}), "
          f"CW {rate(rows, 'cw')[0]:.3f} (wrong {rate(rows, 'cw')[1]}), either "
          f"{np.mean([any(c == r['call'] and t for _, c, t in r['id']) for r in rows]):.3f}; "
          f"trusted IDs with no ID sent: {sum(1 for r in rows for *_, t in r['none'] if t)} in {n}")
    print(f"hints: right {hints(rows)[0]}, wrong {hints(rows)[1]}; "
          f"with no ID sent: {sum(1 for r in rows for *_, t in r['none'] if not t)}")


if __name__ == "__main__":
    main()
