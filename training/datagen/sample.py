"""One training transmission: picture → text → encode → channel → labels.

``make_sample(seed)`` is deterministic in ``seed`` and returns a dict:

- ``rx``: received audio, float32 at ``fs``;
- ``clean``: the transmitted picture at the mode's size, uint8 RGB;
- ``text``: the overlaid strings and their boxes (mode pixels);
- ``line_starts``: the true line-start sample of every line in ``rx``, in the
  decoder's own convention (``_line_grid`` on the clean, skewed, unpadded
  audio, then carried through padding, glitches and the receive filter);
- ``meta``: mode, encoder, SNR, offset, drift, clock skew, glitches, channel.

Labels never come from decoding ``rx`` itself.
"""
from __future__ import annotations

import random
from dataclasses import asdict

import numpy as np
from hfchannel import sstv as hfsstv
from hfchannel.channel import (
    AGC,
    CW,
    QSB,
    RTTY,
    SSTV,
    Buzz,
    Carrier,
    ChannelConfig,
    Crashes,
    DigitalCrowd,
    Tap,
    Voice,
    active_power,
    apply_channel,
    rx_delay_samples,
)
from scipy.fft import next_fast_len
from scipy.signal import resample_poly

from open_sstv.core.decoder import _line_grid
from open_sstv.core.dsp_utils import sstv_bandpass
from open_sstv.core.modes import MODE_TABLE, Mode
from open_sstv.core.vis import detect_vis_afc
from training.datagen.content import base_image
from training.datagen.templates import render_onair
from training.datagen.text import render_stacked, render_text
from training.datagen.wordart import render_varied

FS = 48_000          # rate of the delivered audio and labels
GEN_FS = 16_000      # rate the transmitter and channel run at (see make_sample)
UP = FS // GEN_FS

# Weighted toward what we hear on air (onair/ is mostly Martin and Scottie).
MODE_WEIGHTS = {
    "robot_36": 4, "martin_m1": 5, "martin_m2": 4, "scottie_s1": 5, "scottie_s2": 3,
    "scottie_dx": 1, "pd_50": 1, "pd_90": 2, "pd_120": 2, "pd_160": 1, "pd_180": 1,
}
#: ``--profile rgb_weak``: the weak Martin and Scottie pictures TextNet
#: read worst on air (a Martin M2 at -9 dB read KA0RG as KA0RC).
PROFILES = {
    "rgb_weak": {"modes": {"martin_m1": 1, "martin_m2": 1, "scottie_s1": 1, "scottie_s2": 1},
                 "snr": (-8.0, 6.0)},
    # ``--profile big_text``: big, bold lettering deep in the noise, as on an
    # on-air Scottie S1 whose "CQ SSTV" the detector missed. Text height is
    # a fraction of the picture's height.
    "big_text": {"modes": {"martin_m1": 4, "martin_m2": 3, "scottie_s1": 4, "scottie_s2": 3,
                           "robot_36": 2, "pd_90": 1, "pd_120": 1},
                 "snr": (-10.0, 2.0), "text": {"n": (1, 3), "px": (1 / 8, 1 / 3.2), "big": True}},
    # ``--profile stacked``: one or two words stacked letter by letter down
    # the picture (as "KG5JJ" down an on-air card's edge), with ordinary
    # lines beside them. Every mode and channel, as the default draw.
    "stacked": {"stacked": (1, 2)},
    # ``--profile varied``: word art, blocks of touching lines, all sizes,
    # faint and badly levelled pictures (``datagen.wordart``). Every mode and
    # channel, as the default draw.
    "varied": {"varied": True},
    # ``--profile onair``: the layouts stations use most (``datagen.templates``).
    "onair": {"onair": True},
}
_HF_ALIAS = {"robot_36": "Robot36", "martin_m1": "MartinM1", "martin_m2": "MartinM2",
             "scottie_s1": "ScottieS1", "scottie_s2": "ScottieS2"}


# --------------------------------------------------------------------------
# Channel
# --------------------------------------------------------------------------

def random_channel(rng: random.Random, duration_s: float,
                   snr_range: tuple[float, float] | None = None) -> ChannelConfig:
    """A channel drawn from wide ranges; named presets are only anchors."""
    snr = rng.uniform(-6.0, 22.0) if rng.random() < 0.85 else rng.uniform(22.0, 35.0)
    if snr_range is not None:
        snr = rng.uniform(*snr_range)
    # Multipath: none, one fading path, or Watterson two-path.
    kind = rng.choices(["flat", "one", "two", "flutter"], weights=[2, 2, 5, 1])[0]
    if kind == "flat":
        taps = (Tap(),)
    elif kind == "one":
        taps = (Tap(spread_hz=rng.uniform(0.05, 1.5), k_db=rng.choice([None, rng.uniform(0, 15)])),)
    else:
        spread = rng.uniform(5.0, 25.0) if kind == "flutter" else np.exp(rng.uniform(np.log(0.05), np.log(3.0)))
        delay = rng.uniform(0.2, 4.0) if kind != "flutter" else rng.uniform(0.2, 7.0)
        taps = (Tap(0.0, 0.0, spread, k_db=rng.choice([None, None, rng.uniform(0, 12)])),
                Tap(delay, -rng.uniform(0, 8), spread * rng.uniform(0.6, 1.4)))
    qsb = QSB(rng.uniform(1.0, 10.0), rng.uniform(5.0, 40.0)) if rng.random() < 0.5 else None
    qrn: list = []
    if rng.random() < 0.3:
        qrn.append(Crashes(rate_hz=np.exp(rng.uniform(np.log(0.05), np.log(3.0))),
                           level_db=rng.uniform(0, 25), decay_ms=rng.uniform(5, 60)))
    if rng.random() < 0.1:
        qrn.append(Buzz(rate_hz=rng.choice([100.0, 120.0, rng.uniform(200, 4000)]),
                        level_db=rng.uniform(-10, 10)))
    qrm: list = []
    for _ in range(rng.choices([0, 1, 2], weights=[6, 3, 1])[0]):
        start = rng.uniform(0, duration_s * 0.8)
        dur = rng.choice([None, rng.uniform(2, duration_s)])
        lvl = rng.uniform(-25, 0)
        k = rng.choice(["cw", "rtty", "voice", "crowd", "carrier", "sstv"])
        common = dict(level_db=lvl, start_s=start, duration_s=dur,
                      fade_spread_hz=rng.choice([0.0, rng.uniform(0.1, 1.0)]))
        if k == "cw":
            qrm.append(CW(freq_hz=rng.uniform(400, 2600), wpm=rng.uniform(12, 35), **common))
        elif k == "rtty":
            qrm.append(RTTY(mark_hz=rng.uniform(900, 2600), **common))
        elif k == "voice":
            qrm.append(Voice(offset_hz=rng.uniform(-600, 600), pitch_hz=rng.uniform(90, 220),
                             inverted=rng.random() < 0.3, **common))
        elif k == "crowd":
            qrm.append(DigitalCrowd(count=rng.randint(3, 15), **common))
        elif k == "carrier":
            qrm.append(Carrier(freq_hz=rng.uniform(300, 2700), drift_hz_per_s=rng.uniform(-2, 2), **common))
        else:
            qrm.append(SSTV(mode=rng.choice(list(_HF_ALIAS.values())), offset_hz=rng.uniform(-200, 200), **common))
    agc = AGC(attack_ms=rng.uniform(1, 10), hang_ms=rng.uniform(0, 500), decay_db_per_s=rng.uniform(10, 80),
              max_gain_db=rng.uniform(6, 25)) if rng.random() < 0.8 else None
    lo, hi = rng.uniform(150, 450), rng.uniform(2400, 3100)
    return ChannelConfig(
        snr_db=snr, taps=taps,
        offset_hz=rng.gauss(0, 40) if rng.random() < 0.8 else rng.uniform(-150, 150),
        drift_hz_per_min=rng.gauss(0, 3) if rng.random() < 0.5 else 0.0,
        qsb=qsb, qrn=tuple(qrn), qrm=tuple(qrm), rx_filter=(lo, hi), agc=agc,
        output_rms_dbfs=rng.uniform(-30, -12),
    )


# --------------------------------------------------------------------------
# Transmission
# --------------------------------------------------------------------------

def _encode(img, mode: str, rng: random.Random) -> tuple[np.ndarray, str, float]:
    """Audio at the nominal rate. With the hfchannel encoder, a sender clock
    error is simulated by synthesising at ``FS * (1 + skew)`` and playing the
    samples back at ``FS``."""
    if rng.random() < 0.85:
        skew = rng.gauss(0, 120e-6) if rng.random() < 0.7 else rng.uniform(-800e-6, 800e-6)
        x = hfsstv.encode(img, mode, fs=GEN_FS * (1 + skew))
        return x.astype(np.float64), "hfchannel", skew
    from open_sstv.core.encoder import encode

    x = encode(img, Mode(mode), sample_rate=GEN_FS).astype(np.float64) / 32768.0
    return x, "open_sstv", 0.0


def _glitch(x: np.ndarray, rng: random.Random) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Sender audio dropouts and repeats: (position, +inserted / −dropped)."""
    edits = []
    if rng.random() < 0.15:
        for pos in sorted(rng.sample(range(int(GEN_FS * 3), max(int(GEN_FS * 4), x.size - GEN_FS)), rng.randint(1, 3))):
            edits.append((pos, rng.choice([-1, 1]) * rng.randint(int(0.003 * GEN_FS), int(0.08 * GEN_FS))))
    out, last, shift = [], 0, 0
    for pos, n in edits:
        out.append(x[last:pos])
        if n > 0:  # repeat or silence, as an underrun does
            out.append(x[pos - n:pos] if rng.random() < 0.5 else np.zeros(n))
            last = pos
        else:
            last = pos - n
        shift += n
    out.append(x[last:])
    return np.concatenate(out), edits


def _map_through(starts: np.ndarray, edits: list[tuple[int, int]]) -> np.ndarray:
    """Carry sample positions through the glitch edits (dropped lines → NaN)."""
    out = starts.astype(np.float64).copy()
    for pos, n in edits:
        if n > 0:
            out[starts >= pos] += n
        else:
            gone = (starts >= pos) & (starts < pos - n)
            out[starts >= pos - n] += n
            out[gone] = np.nan
    return out


def true_line_starts(x: np.ndarray, mode: str) -> np.ndarray | None:
    """The decoder's line grid on clean audio: the label's coordinate system."""
    f = sstv_bandpass(x, GEN_FS)
    vis = detect_vis_afc(f, GEN_FS)
    if vis is None:
        return None
    spec = MODE_TABLE[Mode(mode)]
    return np.asarray(_line_grid(spec, f, GEN_FS, vis.end, vis.offset_hz, refine=True), np.float64)


def tap_power(taps, n: int, ch_seed: int, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each tap's power at sample indices ``at`` (GEN_FS), and its delay in samples.

    Rebuilds each tap's fading exactly as ``hfchannel.channel._multipath``
    draws it (the first of the channel seed's spawned streams). ``at`` may
    have any shape; the power has shape ``(taps, *at.shape)``.
    """
    from hfchannel.channel import doppler_process

    rng = np.random.default_rng(np.random.SeedSequence(ch_seed).spawn(8)[0])
    gains = np.array([10 ** (t.gain_db / 20) for t in taps])
    gains = gains / np.sqrt(np.sum(gains**2))
    idx = np.clip(np.nan_to_num(at, nan=0).astype(np.int64), 0, n - 1)
    pw, dl = [], []
    for g, tp in zip(gains, taps, strict=True):
        if tp.spread_hz > 0:
            h = doppler_process(n, GEN_FS, tp.spread_hz, rng)
            if tp.k_db is not None:
                k = 10 ** (tp.k_db / 10)
                spec = np.exp(1j * rng.uniform(0, 2 * np.pi))
                h = np.sqrt(k / (k + 1)) * spec + np.sqrt(1 / (k + 1)) * h
            p = np.abs(g * h[idx]) ** 2
        else:
            p = np.full(idx.shape, g * g)
        pw.append(p)
        dl.append(round(tp.delay_ms / 1000 * GEN_FS))
    return np.asarray(pw), np.asarray(dl, np.float64)


def tap_delays(cfg: ChannelConfig, n: int, ch_seed: int, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Power-weighted and dominant multipath delay (GEN_FS samples) at ``at``."""
    pw, d = tap_power(cfg.taps, n, ch_seed, at)
    centroid = (pw * d[:, None]).sum(0) / (pw.sum(0) + 1e-12)
    return centroid, d[np.argmax(pw, axis=0)]


def line_dominant_delay(taps, n: int, ch_seed: int, starts: np.ndarray, span: float, k: int = 32) -> np.ndarray:
    """Delay (GEN_FS samples) of the path with the most power over each line.

    Under fast (flutter) fading the strongest path changes within a line,
    so the path that is strongest at the sync pulse need not carry the
    line's pixels. Summing power over ``k`` points across ``span`` samples
    picks the path that carries most of them; for slow fading it equals
    the dominant path at the sync.
    """
    at = starts[:, None] + np.linspace(0.0, span, k)[None, :]
    pw, d = tap_power(taps, n, ch_seed, at)
    return d[np.argmax(pw.sum(-1), axis=0)]


def make_sample(seed: int, *, with_text: bool = True, profile: str | None = None) -> dict:
    rng = random.Random(seed)
    prof = PROFILES[profile] if profile else {}
    weights = prof.get("modes", MODE_WEIGHTS)
    mode = rng.choices(list(weights), weights=list(weights.values()))[0]
    m = hfsstv.get_mode(mode)
    size = m.size
    img, content_has_text = base_image(size, rng)
    n_text = rng.choice([1, 2, 3, 4]) if prof else None
    tp = prof.get("text")
    if not with_text:
        items = []
    elif prof.get("varied"):
        items = render_varied(img, rng)
    elif prof.get("onair"):
        items = render_onair(img, rng)
    elif tp:
        items = render_text(img, rng, n=rng.randint(*tp["n"]), min_px=int(size[1] * tp["px"][0]),
                            max_px=int(size[1] * tp["px"][1]), big=tp["big"])
    else:
        items = render_text(img, rng, n=n_text, min_px=max(8, size[1] // 30), max_px=size[1] // 4)
    if with_text and prof.get("stacked"):
        if rng.random() < 0.4:
            items = items[:1]
        items += render_stacked(img, rng, avoid=items, n=rng.randint(*prof["stacked"]))
    clean = np.asarray(img.convert("RGB"))

    x, encoder, skew = _encode(img, mode, rng)
    starts = true_line_starts(np.concatenate([x, np.zeros(next_fast_len(x.size) - x.size)]), mode)
    x, edits = _glitch(x, rng)
    lead, tail = int(rng.uniform(0.3, 3.0) * GEN_FS), int(rng.uniform(0.3, 2.0) * GEN_FS)
    # Some recordings start after the VIS, as the watchdog-cut WAVs do.
    cut = 0
    if rng.random() < 0.1:
        cut = int(rng.uniform(0.0, 0.7) * GEN_FS) + int(hfsstv.vis_duration_s() * GEN_FS)
        lead = 0
    tx = np.concatenate([np.zeros(lead), x[cut:], np.zeros(tail)])
    # FFT-friendly length: the Hilbert transforms dominate the cost otherwise.
    tx = np.concatenate([tx, np.zeros(next_fast_len(tx.size) - tx.size)])
    sig_pow = active_power(x, GEN_FS)
    cfg = random_channel(rng, tx.size / GEN_FS, prof.get("snr"))
    ch_seed = rng.randrange(2**31)
    rx = apply_channel(tx, GEN_FS, cfg, seed=ch_seed, signal_power=sig_pow)

    if starts is not None:
        starts = _map_through(starts, edits) + lead - cut + rx_delay_samples(cfg, GEN_FS, freq_hz=1200.0)
        c, dom = tap_delays(cfg, tx.size, ch_seed, starts)
        span = MODE_TABLE[Mode(mode)].line_time_ms / 1000 * GEN_FS
        dom_line = line_dominant_delay(cfg.taps, tx.size, ch_seed, starts, span)
        starts, centroid, dominant, dominant_line = (
            starts * UP, (starts + c) * UP, (starts + dom) * UP, (starts + dom_line) * UP)
    else:
        centroid = dominant = dominant_line = None
    # The channel ends in the receiver's SSB filter, so nothing above GEN_FS/2
    # survives; deliver at the decoder's usual rate.
    rx = resample_poly(rx, UP, 1)
    meta_edits = [(p * UP, n * UP) for p, n in edits]
    return {
        "rx": rx.astype(np.float32),
        "fs": FS,
        "clean": clean,
        "text": [asdict(t) for t in items],
        "content_has_text": content_has_text,
        "line_starts": starts,
        "line_starts_centroid": centroid,
        "line_starts_dominant": dominant,
        "line_starts_dominant_line": dominant_line,
        "meta": {
            "seed": seed, "mode": mode, "encoder": encoder, "skew_ppm": skew * 1e6,
            "channel_seed": ch_seed, "glitches": meta_edits, "lead": lead * UP, "cut": cut * UP, "snr_db": cfg.snr_db,
            "offset_hz": cfg.offset_hz, "drift_hz_per_min": cfg.drift_hz_per_min,
            "taps": [(t.delay_ms, t.gain_db, t.spread_hz) for t in cfg.taps],
            "channel": repr(cfg)[:2000],
        },
    }
