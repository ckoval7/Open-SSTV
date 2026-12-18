# SPDX-License-Identifier: GPL-3.0-or-later
"""Station IDs sent after a picture: FSK ID, then CW ID.

Senders identify in one of three ways after the image: an FSK ID
(MMSSTV, QSSTV and others; ``core.fskid``), a CW ID (``core.cwid``), or
both, FSK first. ``find_station_ids`` reads whichever are there, in the
audio from the end of a picture to ``LISTEN_S`` later or the next
picture's header, whichever is sooner.

Each ID is ``trusted`` or a hint. Scored on every hfchannel preset
(``training/eval_station_ids.py``, 840 IDs at -5 to 20 dB):

- an FSK ID is trusted when at most one of its bits is weak. The 6-bit
  checksum alone lets a fade through about once in 40 reads; with the
  weak-bit test, 1 wrong in 548 trusted reads, keeping 95 % of right ones;
- a CW ID has no checksum. It is kept only when a callsign parses out of
  its text, and trusted from a quality of ``CW_TRUSTED`` (1 wrong in 37 on
  the bench; fading breaks CW, so most reads there are hints).

Show trusted IDs as the sender's call. Hints are still worth passing to
text recognition (``textnet.read_text(known_calls=...)``), which only
takes a call the picture itself supports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from open_sstv.core.cwid import decode_cwid
from open_sstv.core.fskid import FskId, decode_fskid

#: How long after a picture to look for an ID. A CW ID of "DE" and a
#: six-character call at 12 WPM takes about 9 s; an FSK ID about 2 s.
LISTEN_S = 20.0
#: CW reads at or above this quality are trusted (see the module notes).
CW_TRUSTED = 0.8
#: FSK frames with more weak bits than this are hints.
FSK_MAX_WEAK_BITS = 1
#: An ID can begin before the estimated end of the picture: a picture found
#: by its line sync can run on into its own ID by a line or two.
_LEAD_S = 1.5


@dataclass(frozen=True, slots=True)
class StationId:
    """One ID: ``kind`` (``"fsk"`` or ``"cw"``), the ``text`` read, the
    ``calls`` in it, where it is (``start_s``, ``end_s``), a
    ``confidence`` (FSK: the frame score, 0.72 and up; CW: the reading's
    quality, 0.6 to 1) and whether it is ``trusted`` (see the module
    notes)."""

    kind: Literal["fsk", "cw"]
    text: str
    calls: tuple[str, ...]
    start_s: float
    end_s: float
    confidence: float
    trusted: bool = True

    @property
    def call(self) -> str | None:
        """The ID's callsign: the first call in it, or ``None``."""
        return self.calls[0] if self.calls else None


def find_station_ids(samples: NDArray, fs: int, *, after_s: float,
                     until_s: float | None = None) -> list[StationId]:
    """Read the IDs sent after a picture that ended at ``after_s``.

    ``samples`` is mono audio at ``fs`` Hz. The search runs to ``until_s``
    (for example the next picture's header) or ``LISTEN_S`` past
    ``after_s``, whichever is sooner. Returns FSK IDs, then the CW ID if
    there is one, in time order.
    """
    x = np.asarray(samples)
    if x.ndim != 1 or x.size == 0 or fs < 1000:
        return []
    end = min(x.size / fs, after_s + LISTEN_S, np.inf if until_s is None else until_s)
    if end - after_s < 0.5:
        return []
    out = [
        _from_fsk(h)
        for h in decode_fskid(x, fs, start_s=max(0.0, after_s - _LEAD_S), end_s=end)
    ]
    # A CW ID follows the FSK ID when a station sends both.
    cw_from = max([after_s] + [s.end_s for s in out])
    cw = decode_cwid(x, fs, start_s=cw_from, end_s=end)
    if cw is not None and cw.calls:
        out.append(StationId("cw", cw.text, cw.calls, cw.start_s, cw.end_s, cw.quality,
                             cw.quality >= CW_TRUSTED))
    return out


def _from_fsk(h: FskId) -> StationId:
    return StationId("fsk", h.text, (h.text,), h.start_s, h.end_s, h.score,
                     h.weak_bits <= FSK_MAX_WEAK_BITS)


def scan_fsk_ids(samples: NDArray, fs: int) -> list[StationId]:
    """Every FSK ID anywhere in ``samples``, for a recording whose picture
    did not decode. Safe to run over picture audio: on 824 recordings, the
    checksum, score and callsign tests passed nothing that was not an ID.
    (CW needs the picture's end to tell an ID from a neighbour, so it is
    not scanned.)"""
    return [_from_fsk(h) for h in decode_fskid(samples, fs)]


def callsigns(ids: list[StationId] | tuple[StationId, ...], *,
              trusted_only: bool = True) -> list[str]:
    """The distinct callsigns in ``ids``, FSK ones first (they are checksummed).

    Only trusted IDs count unless ``trusted_only`` is False (for hints to
    text recognition).
    """
    seen: list[str] = []
    for s in sorted(ids, key=lambda s: s.kind != "fsk"):
        if trusted_only and not s.trusted:
            continue
        for c in s.calls:
            if c not in seen:
                seen.append(c)
    return seen


__all__ = ["CW_TRUSTED", "FSK_MAX_WEAK_BITS", "LISTEN_S", "StationId", "callsigns",
           "find_station_ids", "scan_fsk_ids"]
