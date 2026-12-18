# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for station IDs after a picture: ``core.fskid``, ``core.cwid``, ``core.station_id``."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import hilbert

from open_sstv.core import fskid
from open_sstv.core.cw import make_cw
from open_sstv.core.cwid import decode_cwid
from open_sstv.core.fskid import decode_fskid, make_fskid
from open_sstv.core.station_id import callsigns, find_station_ids, scan_fsk_ids

FS = 48_000


def _picture(seconds: float, seed: int = 0) -> np.ndarray:
    """Audio like a picture's: a tone stepping around 1500-2300 Hz every 5 ms."""
    rng = np.random.default_rng(seed)
    f = 1900 + 400 * np.repeat(rng.uniform(-1, 1, int(seconds * 200)), FS // 200)
    return 0.5 * np.sin(2 * np.pi * np.cumsum(f) / FS)


def _cw(text: str, wpm: float = 20, tone: float = 800, level: float = 0.5) -> np.ndarray:
    return make_cw(text, wpm=wpm, tone_hz=tone, sample_rate=FS).astype(np.float64) / 32767 * level


def _noise(x: np.ndarray, snr_db: float, seed: int = 1) -> np.ndarray:
    """White noise at ``snr_db`` in 2500 Hz against a 0.5-amplitude tone."""
    var = 0.125 / 10 ** (snr_db / 10) * (FS / 2) / 2500
    return x + np.random.default_rng(seed).normal(0.0, np.sqrt(var), x.size)


def _gap(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * FS))


# --- FSK ID -------------------------------------------------------------------


def test_fskid_frame_layout() -> None:
    # Leader 0.422 s, then (start + 5 characters + end + checksum) x 6 bits x 22 ms.
    assert make_fskid("K3ABC", FS).size == pytest.approx((0.422 + 8 * 6 * 0.022) * FS, abs=2)
    assert fskid._symbols("K3ABC")[0] == fskid.START
    assert fskid._symbols("K3ABC")[-2] == fskid.END


def test_fskid_round_trip() -> None:
    x = np.concatenate((_gap(1), make_fskid("VE3XYZ", FS), _gap(1)))
    (hit,) = decode_fskid(x, FS)
    assert hit.text == "VE3XYZ"
    assert hit.start_s == pytest.approx(1.422, abs=0.01)
    assert hit.score > fskid.MIN_SCORE


def test_fskid_mistuned_and_noisy() -> None:
    x = np.concatenate((_gap(1), make_fskid("K3ABC", FS), _gap(1)))
    x = np.real(hilbert(x) * np.exp(2j * np.pi * 90 * np.arange(x.size) / FS))
    assert [h.text for h in decode_fskid(_noise(x, -3.0), FS)] == ["K3ABC"]


def test_fskid_bad_checksum_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    real = fskid._symbols
    monkeypatch.setattr(fskid, "_symbols", lambda t: [*real(t)[:-1], real(t)[-1] ^ 1])
    x = np.concatenate((_gap(1), make_fskid("K3ABC", FS), _gap(1)))
    monkeypatch.setattr(fskid, "_symbols", real)
    assert decode_fskid(x, FS) == []


def test_fskid_needs_a_callsign_unless_told_otherwise() -> None:
    x = np.concatenate((_gap(1), make_fskid("HELLO", FS), _gap(1)))
    assert decode_fskid(x, FS) == []
    assert [h.text for h in decode_fskid(x, FS, require_call=False)] == ["HELLO"]


def test_fskid_window() -> None:
    x = np.concatenate((_gap(1), make_fskid("K3ABC", FS), _gap(5)))
    assert decode_fskid(x, FS, start_s=3.0) == []
    assert [h.text for h in decode_fskid(x, FS, start_s=0.5, end_s=3.0)] == ["K3ABC"]


def test_picture_audio_is_not_an_fskid() -> None:
    assert decode_fskid(_noise(_picture(30.0), 10.0), FS) == []


# --- CW ID --------------------------------------------------------------------


@pytest.mark.parametrize(("wpm", "tone"), [(15, 600), (20, 800), (30, 1000), (25, 1800)])
def test_cwid_after_a_picture(wpm: float, tone: float) -> None:
    x = np.concatenate((_picture(4.0), _gap(0.5), _cw("DE K3ABC", wpm, tone), _gap(2)))
    got = decode_cwid(_noise(x, 10.0), FS, start_s=4.0)
    assert got is not None
    assert got.text == "DE K3ABC"
    assert got.calls == ("K3ABC",)
    assert got.wpm == pytest.approx(wpm, rel=0.1)
    assert got.freq_hz == pytest.approx(tone, abs=10)
    assert got.start_s == pytest.approx(4.5, abs=0.05)


def test_cwid_neighbour_keyed_through_the_picture_is_not_an_id() -> None:
    n = 14 * FS
    neighbour = np.zeros(n)
    msg = _cw("CQ CQ DE N0CALL N0CALL K", 22, 1200, 0.4)
    for pos in range(0, n, msg.size + FS // 2):
        m = min(msg.size, n - pos)
        neighbour[pos : pos + m] = msg[:m]
    x = np.concatenate((_picture(4.0), _gap(10.0))) + neighbour
    assert decode_cwid(_noise(x, 15.0), FS, start_s=4.0) is None


def test_cwid_much_weaker_than_the_picture_is_not_an_id() -> None:
    x = np.concatenate((_picture(4.0), _gap(0.5), _cw("DE K3ABC", level=0.05), _gap(2)))
    assert decode_cwid(_noise(x, 20.0), FS, start_s=4.0) is None


def test_cwid_that_starts_too_late_is_not_an_id() -> None:
    x = np.concatenate((_picture(4.0), _gap(5.0), _cw("DE K3ABC"), _gap(2)))
    assert decode_cwid(_noise(x, 15.0), FS, start_s=4.0) is None


def test_cwid_noise_alone_reads_nothing() -> None:
    x = np.concatenate((_picture(4.0), _gap(10.0)))
    assert decode_cwid(_noise(x, 5.0), FS, start_s=4.0) is None


# --- both -------------------------------------------------------------------


def test_find_station_ids_reads_fsk_then_cw() -> None:
    x = np.concatenate((_picture(4.0), _gap(0.3), make_fskid("K3ABC", FS), _gap(0.5),
                        _cw("DE K3ABC", 25, 900), _gap(2)))
    ids = find_station_ids(_noise(x, 10.0), FS, after_s=4.0)
    assert [(s.kind, s.call) for s in ids] == [("fsk", "K3ABC"), ("cw", "K3ABC")]
    assert ids[0].end_s < ids[1].start_s
    assert callsigns(ids) == ["K3ABC"]


def test_find_station_ids_stops_at_until() -> None:
    x = np.concatenate((_picture(4.0), _gap(3.0), make_fskid("K3ABC", FS), _gap(1)))
    assert find_station_ids(x, FS, after_s=4.0, until_s=6.0) == []
    assert len(find_station_ids(x, FS, after_s=4.0)) == 1


def test_cw_without_a_callsign_is_dropped() -> None:
    x = np.concatenate((_picture(4.0), _gap(0.5), _cw("TNX 73"), _gap(2)))
    assert find_station_ids(_noise(x, 15.0), FS, after_s=4.0) == []


def test_callsigns_puts_fsk_first() -> None:
    x = np.concatenate((_picture(4.0), _gap(0.3), make_fskid("W1AW", FS), _gap(0.5),
                        _cw("DE K3ABC"), _gap(2)))
    assert callsigns(find_station_ids(x, FS, after_s=4.0)) == ["W1AW", "K3ABC"]


def test_scan_fsk_ids_anywhere() -> None:
    x = np.concatenate((_picture(10.0), make_fskid("K3ABC", FS), _picture(5.0, seed=2)))
    assert [s.call for s in scan_fsk_ids(_noise(x, 10.0), FS)] == ["K3ABC"]


@pytest.mark.parametrize("samples", [np.zeros(0), np.zeros((2, 100)), np.zeros(100)])
def test_degenerate_input(samples: np.ndarray) -> None:
    assert decode_fskid(samples, FS) == []
    assert decode_cwid(samples, FS) is None
    assert find_station_ids(samples, FS, after_s=0.0) == []


def test_a_faded_fsk_frame_is_a_hint() -> None:
    """Bits that barely favour their tone (a fade) make the frame a hint, not an ID."""
    frame = make_fskid("K3ABC", FS)
    bit = int(round(fskid.BIT_S * FS))
    lead = int(round(0.422 * FS))
    bits = [(v >> j) & 1 for v in fskid._symbols("K3ABC") for j in range(6)]
    t = np.arange(bit) / FS
    for i in (7, 15, 22, 29):  # callsign bits: add the other tone at 80 %
        other = fskid.ZERO_HZ if bits[i] else fskid.ONE_HZ
        frame[lead + i * bit : lead + (i + 1) * bit] += 0.4 * np.sin(2 * np.pi * other * t)
    x = np.concatenate((_picture(4.0), _gap(0.3), frame, _gap(1)))
    (sid,) = find_station_ids(x, FS, after_s=4.0)
    assert sid.call == "K3ABC"
    assert not sid.trusted
    assert callsigns([sid]) == []
    assert callsigns([sid], trusted_only=False) == ["K3ABC"]


def test_a_steady_cw_id_is_trusted() -> None:
    x = np.concatenate((_picture(4.0), _gap(0.5), _cw("DE K3ABC K", 20, 800), _gap(2)))
    (sid,) = find_station_ids(_noise(x, 15.0), FS, after_s=4.0)
    assert (sid.call, sid.trusted) == ("K3ABC", True)
    assert type(sid.trusted) is bool  # plain bool: it goes to Qt signals and JSON
    assert sid.confidence > 0.8


def test_a_faded_cw_id_is_a_hint() -> None:
    """A mark of the call 10 dB down (a fade): read, maybe, but not trusted."""
    cw = _cw("DE K3ABC", 20, 800)
    unit = int(1.2 / 20 * FS)
    # "DE " is 7+3+1 +7 units = 18 units; K is -.- : fade its middle dot.
    a = (18 + 4) * unit
    cw[a : a + unit] *= 0.3
    x = np.concatenate((_picture(4.0), _gap(0.5), cw, _gap(2)))
    ids = find_station_ids(_noise(x, 25.0), FS, after_s=4.0)
    assert all(not s.trusted for s in ids)


def test_cw_reads_through_slow_fading() -> None:
    """The grid decoder keeps marks a slow fade weakens (a 0.5 Hz swell, 6 dB deep)."""
    cw = _cw("DE VE3XYZ", 25, 900)
    t = np.arange(cw.size) / FS
    cw = cw * (0.5 + 0.5 * (0.5 + 0.5 * np.cos(2 * np.pi * 0.5 * t)))
    x = np.concatenate((_picture(4.0), _gap(0.5), cw, _gap(2)))
    got = decode_cwid(_noise(x, 15.0), FS, start_s=4.0)
    assert got is not None
    assert got.calls == ("VE3XYZ",)
