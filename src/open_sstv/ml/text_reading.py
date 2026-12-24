# SPDX-License-Identifier: GPL-3.0-or-later
"""The text on a received picture, ready for the GUI and the CLI.

``read_picture_text`` runs TextNet (``ml.textnet``) on a decoded image,
with the callsigns from the sender's FSK or CW ID (``core.station_id``)
as hints, and returns a ``PictureText``. Only ``confident`` lines are
meant to be shown: the rest are the model's guesses.

``PictureText.sender_call`` picks the sender's callsign from the text when
the text makes it clear: the call after ``DE``, or else the only call read
other than the user's own. Pictures often carry both stations' calls, so
any other case gives ``None`` rather than a guess.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from open_sstv.core import callsign
from open_sstv.core.station_id import StationId, callsigns
from open_sstv.ml.textnet import TextRead, read_text

if TYPE_CHECKING:
    from open_sstv.core.deep_search import DeepImage

_log = logging.getLogger(__name__)

#: Where a decoded PIL image carries its ``AudioPlanes`` (``Image.info``).
AUDIO_INFO_KEY = "open_sstv.audio_planes"
#: Live receive puts ``(recording, sample_rate, mode)`` here instead; the
#: first read restores the picture from it (``audio_planes.restored_copy``),
#: keeps that under ``RESTORED_INFO_KEY`` and drops the recording.
RECORDING_INFO_KEY = "open_sstv.recording"
RESTORED_INFO_KEY = "open_sstv.restored_copy"
#: Margin, in rows, for a picture 256 rows tall (scaled with picture
#: height). While a picture is coming in, lines ending within this many rows
#: of the last row received are skipped, since they may be only partly
#: painted. With cuts drawn through the card corpus's text lines, a 4-row
#: margin let 3 wrong calls through in 2,912 cuts, and a 2-row margin let 10
#: through.
LIVE_MARGIN = 4


@dataclass(frozen=True, slots=True)
class PictureText:
    """Every line TextNet read on one picture, top to bottom."""

    reads: tuple[TextRead, ...]

    @property
    def confident(self) -> tuple[TextRead, ...]:
        """The lines to show: confident reads, or reads a station ID confirms."""
        return tuple(r for r in self.reads if r.confident)

    @property
    def shown(self) -> tuple[TextRead, ...]:
        """The lines to show: the confident ones, and doubtful ones with
        enough sure characters (``TextRead.shown``). Show each as
        ``TextRead.marked``, its unsure characters as "?"."""
        return tuple(r for r in self.reads if r.shown)

    @property
    def calls(self) -> tuple[str, ...]:
        """The distinct callsigns in the confident lines, in reading order."""
        out: list[str] = []
        for r in self.confident:
            for tk in callsign.tokens(r.text):
                if tk.kind == "call" and tk.text not in out:
                    out.append(tk.text)
        return tuple(out)

    def sender_call(self, own_call: str = "") -> str | None:
        """The sender's callsign, when the confident text makes it clear.

        A call right after ``DE`` is the sender's (and when it is
        ``own_call``, the picture is the user's own: ``None``). Otherwise,
        the only call read that is not ``own_call`` (the user's, which a
        reply picture often shows). ``None`` when neither rule settles it.
        """
        own = callsign.normalize(own_call) if own_call else ""
        for r in self.confident:
            words = [tk.text for tk in callsign.tokens(r.text)]
            for a, b in zip(words, words[1:], strict=False):
                if a == "DE" and callsign.is_callsign(b):
                    return None if b == own else b
        others = [c for c in self.calls if c != own]
        return others[0] if len(others) == 1 else None

    def summary(self) -> str:
        """The shown lines, unsure characters as "?", joined with `` · ``
        (empty when there are none)."""
        return " · ".join(r.marked for r in self.shown)


def attach_reading(result: DeepImage) -> None:
    """Give a ``deep_search`` image what ``read_picture_text`` reads it from.

    That is its audio planes and its smoother copy, when it has them.
    """
    from open_sstv.ml.audio_planes import RestoredCopy  # noqa: PLC0415

    if result.audio is None:
        return
    result.image.info[AUDIO_INFO_KEY] = result.audio
    if result.text_rgb is not None:
        result.image.info[RESTORED_INFO_KEY] = RestoredCopy(result.text_rgb, result.audio, 0, 0)


def read_picture_text(image: object,
                      station_ids: Iterable[StationId] = (),
                      likely_calls: Sequence[str] = (),
                      recent_calls: Sequence[str] = ()) -> PictureText | None:
    """Read the text on ``image`` (a PIL image or an ``(H, W, 3)`` array).

    ``station_ids`` are the IDs read after the picture; all their calls,
    trusted or not, are hints (TextNet only takes one the pixels support).
    ``likely_calls`` (the log) and ``recent_calls`` (the user's own,
    stations heard lately) are callsigns the picture may well show
    (``textnet.read_line``).
    A picture decoded from audio here can carry the audio behind its
    pixels (``ml.audio_planes``) in its PIL ``info`` under
    ``AUDIO_INFO_KEY``; a recognizer trained on them reads them too. A
    live picture carries its recording under ``RECORDING_INFO_KEY``
    instead: the text is read on a picture restored from it, with its
    audio, and the boxes are moved onto the live picture.
    Returns ``None`` when the TextNet weights are not installed.
    """
    from open_sstv.ml.textnet import load_weights  # noqa: PLC0415

    weights = load_weights()
    if weights is None:
        return None
    rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)  # type: ignore[union-attr]
    hints: Sequence[str] = callsigns(list(station_ids), trusted_only=False)
    calls = {"known_calls": hints, "likely_calls": likely_calls, "recent_calls": recent_calls}
    info = getattr(image, "info", None)
    if not isinstance(info, dict):
        return PictureText(tuple(read_text(rgb, weights, **calls)))
    if RECORDING_INFO_KEY in info:
        info[RESTORED_INFO_KEY] = _restore(image, info.pop(RECORDING_INFO_KEY))
    copy = info.get(RESTORED_INFO_KEY)
    if copy is None:
        return PictureText(tuple(read_text(rgb, weights, audio=info.get(AUDIO_INFO_KEY), **calls)))
    reads = read_text(copy.rgb, weights, audio=copy.audio, **calls)
    h, w = rgb.shape[:2]
    return PictureText(tuple(_moved(r, copy.dy, copy.dx, w, h) for r in reads))


def read_partial_text(image: object, rows: int,
                      likely_calls: Sequence[str] = (),
                      recent_calls: Sequence[str] = ()) -> PictureText | None:
    """Read the text on the first ``rows`` rows of a picture still being received.

    ``image`` is a PIL image or an ``(H, W, 3)`` array of the picture's full
    size. Lines ending within ``LIVE_MARGIN`` rows (scaled to the picture's
    height) of row ``rows`` are left out until more of the picture is in.
    No station IDs or audio planes are used, since they arrive after the
    picture. ``likely_calls`` and ``recent_calls`` work as in
    ``read_picture_text``. Returns ``None`` if the TextNet weights are
    missing.
    """
    from open_sstv.ml.textnet import load_weights  # noqa: PLC0415

    weights = load_weights()
    if weights is None:
        return None
    rgb = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)  # type: ignore[union-attr]
    rows = min(max(int(rows), 0), rgb.shape[0])
    margin = max(LIVE_MARGIN, round(LIVE_MARGIN * rgb.shape[0] / 256))
    if rows <= margin:
        return PictureText(())
    # Live updates can run up to 16 times per picture. Try alternate boxes
    # only when reading the complete picture.
    reads = read_text(np.ascontiguousarray(rgb[:rows]), weights, stacked=False, reread=False,
                      likely_calls=likely_calls, recent_calls=recent_calls)
    reads = [r for r in reads if r.box[3] <= rows - margin]
    from open_sstv.ml.stacked import read_stacked  # noqa: PLC0415
    from open_sstv.ml.textnet import with_stacked  # noqa: PLC0415

    # Preserve the full image scale by filling unreceived rows with black.
    # To avoid showing a partial callsign, wait for 1.5 letter pitches below
    # the column before the live margin, or for the end of the picture.
    h = rgb.shape[0]
    seen = rgb.copy()
    seen[rows:] = 0
    cols = [c for c in read_stacked(seen, likely_calls=likely_calls, recent_calls=recent_calls)
            if min(h, c.box[3] + 1.5 * (c.box[3] - c.box[1]) / max(1, len(c.text.replace(" ", ""))))
            <= (rows if rows >= h else rows - margin)]
    return PictureText(tuple(sorted(with_stacked(reads, cols), key=lambda r: (r.box[1], r.box[0]))))


def _restore(image: object, recording: object) -> object:
    """``audio_planes.restored_copy`` of a live picture, or ``None``."""
    from open_sstv.ml.audio_planes import restored_copy  # noqa: PLC0415

    if not (isinstance(recording, tuple) and len(recording) == 3):
        return None
    audio, fs, mode = recording
    try:
        return restored_copy(audio, int(fs), mode, image)
    except Exception:  # noqa: BLE001 — the live picture is still read without it
        _log.debug("restoring a live picture for text reading failed", exc_info=True)
        return None


def _moved(read: TextRead, dy: int, dx: int, width: int, height: int) -> TextRead:
    """``read`` with its box moved ``dy`` rows and ``dx`` columns, kept on the picture."""
    x0, y0, x1, y1 = read.box
    box = (min(max(x0 + dx, 0), width), min(max(y0 + dy, 0), height),
           min(max(x1 + dx, 0), width), min(max(y1 + dy, 0), height))
    return replace(read, box=box)


__all__ = ["AUDIO_INFO_KEY", "LIVE_MARGIN", "RECORDING_INFO_KEY", "RESTORED_INFO_KEY",
           "PictureText", "attach_reading", "read_partial_text", "read_picture_text"]
