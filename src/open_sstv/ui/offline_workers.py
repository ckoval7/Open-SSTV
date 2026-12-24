# SPDX-License-Identifier: GPL-3.0-or-later
"""One-shot workers for offline encode / decode via in-panel buttons.

These do the same job as the CLI tools (``open-sstv-encode`` /
``open-sstv-decode``) but run on a background ``QThread`` and emit
Qt signals so the GUI can wire the result into the existing image
gallery and status-bar machinery.

Each worker is single-use: the caller constructs it with the operation
args, moves it to a fresh ``QThread``, connects ``thread.started``
to ``worker.run``, then starts the thread.  When ``run`` returns
(success or failure) the worker emits ``finished``; the thread quits;
the caller releases its strong refs in ``thread.finished``.

Why constructor args instead of ``QMetaObject.invokeMethod`` + ``Q_ARG``?
PySide6 6.11's ``Q_ARG`` cannot marshal arbitrary Python objects
(``PIL.Image``, the ``Mode`` StrEnum) across a queued invocation —
the resulting C++ type ``PyObjectWrapper`` doesn't match the slot's
declared ``PyObject`` parameter, and ``Q_ARG(object, ...)`` fails
to look up the meta-type entirely.  Stashing args in ``__init__``
sidesteps the marshalling layer: by the time ``run`` is invoked
(via direct ``thread.started`` signal, no value marshalling) the
args are already attributes on the worker living in its own thread.
This is the same pattern ``_RigConnectWorker`` uses.

The encode worker takes a pre-rendered ``PIL.Image`` rather than a
file path: the TX panel already composites template + photo + QSO
state into a single image for live transmit, so the "Export to
Audio" button reuses that exact composite — no second image picker,
no second mode picker, no separate template wiring.

Worker emit semantics
---------------------

``OfflineDecodeWorker``:
    * ``image_complete(image, mode, vis_code)`` — matches the
      ``RxWorker.image_complete`` signature so the same MainWindow
      slot can handle both live RX and file-decode results.  Only
      fired on a successful decode.
    * ``error(message)`` — file-not-found, no-VIS, unsupported mode,
      or a soundfile import error for FLAC.
    * ``finished()`` — always fires last, exactly once.

``OfflineEncodeWorker``:
    * ``encode_complete(output_path, duration_s, mode)`` — written
      successfully; the GUI shows a status-bar confirmation with the
      filename + duration.
    * ``error(message)`` — encode failure or WAV write failure.
    * ``finished()`` — always fires last, exactly once.
"""
from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from open_sstv.audio.file_io import load_audio_file
from open_sstv.core.deep_search import deep_search
from open_sstv.core.encoder import encode
from open_sstv.core.modes import Mode

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

_log = logging.getLogger(__name__)


class OfflineDecodeWorker(QObject):
    """Decode a WAV / FLAC file into an SSTV image off the GUI thread.

    Single-use.  Path is passed to ``__init__``; call ``run`` (via
    ``thread.started`` signal) to perform the decode.  Result is
    delivered through ``image_complete`` or ``error`` and is always
    followed by ``finished``.
    """

    #: Matches ``RxWorker.image_complete``: (PIL.Image, Mode, vis_code).
    image_complete = Signal(object, object, int)
    #: Matches ``RxWorker.station_ids``: the FSK and CW IDs read after the
    #: image just emitted (a list of ``StationId``), sent right after its
    #: ``image_complete`` when there are any.
    station_ids = Signal(object)
    #: Surfaced to the GUI as a status-bar message.
    error = Signal(str)
    #: Always fired last, exactly once.  The owning thread connects
    #: this to its ``quit`` slot for one-shot cleanup.
    finished = Signal()

    def __init__(self, path: str = "", *, steer: bool = False, read_text: bool = False) -> None:
        """*path* may be empty for unit tests that drive ``decode`` directly.

        ``steer`` lets LineNet adjust line timing (``deep_search``). With
        ``read_text``, and a text model that reads audio, each image keeps
        the audio behind its pixels for the text reader (in its PIL
        ``info``, ``text_reading.AUDIO_INFO_KEY``).
        """
        super().__init__()
        self._path = path
        self._steer = steer
        self._read_text = read_text

    @Slot()
    def run(self) -> None:
        """Decode the file passed at construction time."""
        self.decode(self._path)

    @Slot(str)
    def decode(self, path: str) -> None:
        """Load the audio file and run ``deep_search`` on its samples.

        Emit ``image_complete`` once per image found, in time order,
        including partial images and images without a VIS header.

        Public so unit tests can drive the worker synchronously without
        going through ``thread.started``.  Production callers should
        use the ``__init__(path)`` + ``thread.started → run`` pattern.

        v0.6.14 audit UI-M5: every exception is caught and ``finished``
        is emitted from a ``finally`` — an uncaught ``EOFError`` from an
        empty WAV used to skip ``finished``, so the owning thread never
        quit and "Decode Audio" stayed disabled for the session.
        """
        try:
            self._decode(path)
        except Exception as exc:  # noqa: BLE001 — bubble anything to UI
            _log.exception("offline decode raised")
            self.error.emit(f"Decode failed: {exc}")
        finally:
            self.finished.emit()

    def _decode(self, path: str) -> None:
        try:
            samples, fs = load_audio_file(Path(path))
        except FileNotFoundError as exc:
            self.error.emit(str(exc))
            return
        except ImportError as exc:
            # FLAC requested but soundfile not installed.
            self.error.emit(str(exc))
            return
        except (ValueError, EOFError, wave.Error) as exc:
            self.error.emit(f"Could not read audio file: {exc}")
            return

        if samples.size == 0:
            self.error.emit("Audio file is empty.")
            return

        planes = False
        if self._read_text:
            from open_sstv.ml.textnet import wants_audio  # noqa: PLC0415

            planes = wants_audio()
        # Drawn like live reception: the clean-up blurs what it smooths.
        found = deep_search(
            samples, fs, denoise=False, steer=self._steer, audio_planes=planes
        )
        if not found:
            self.error.emit("No SSTV image found in file.")
            return
        for result in found:
            if result.audio is not None:
                from open_sstv.ml.text_reading import attach_reading  # noqa: PLC0415

                attach_reading(result)
            self.image_complete.emit(result.image, result.mode, result.vis_code)
            if result.station_ids:
                self.station_ids.emit(list(result.station_ids))


class TextReadWorker(QObject):
    """Read the text on received images (``ml.text_reading``) off the GUI thread.

    Long-lived: MainWindow moves it to its own thread and sends requests
    through a queued signal to ``read``, which answers on ``text_read``.
    Requests are served in order, so a re-read with station-ID hints
    replaces the first read of the same image.
    """

    #: ``(key, PictureText)``: ``key`` is the caller's id for the image.
    text_read = Signal(int, object)

    @Slot(int, object, object, object)
    def read(self, key: int, image: object, station_ids: object, calls: object = None) -> None:
        """Read ``image``; ``station_ids`` (a list of ``StationId``) are hints,
        ``calls`` a ``(likely, recent)`` pair of callsign lists the picture
        may well show (``read_picture_text``)."""
        from open_sstv.core.station_id import StationId  # noqa: PLC0415
        from open_sstv.ml.text_reading import read_picture_text  # noqa: PLC0415

        ids = [s for s in station_ids if isinstance(s, StationId)] if isinstance(
            station_ids, (list, tuple)) else []
        try:
            likely, recent = calls if isinstance(calls, tuple) and len(calls) == 2 else ((), ())
            got = read_picture_text(image, ids, list(likely), list(recent))
        except Exception:  # noqa: BLE001 — a failed read must not reach the GUI
            _log.exception("text reading failed")
            return
        if got is not None:
            self.text_read.emit(key, got)

    @Slot(int, object, int, object)
    def read_partial(self, key: int, image: object, rows: int, calls: object = None) -> None:
        """Read the first ``rows`` rows of a picture still being received.

        Uses ``read_partial_text``. ``calls`` is ``(likely, recent)``.
        Always emits ``text_read``, with ``None`` if nothing could be read,
        so the caller knows the worker is free for the next read.
        """
        from open_sstv.ml.text_reading import read_partial_text  # noqa: PLC0415

        got = None
        try:
            likely, recent = calls if isinstance(calls, tuple) and len(calls) == 2 else ((), ())
            got = read_partial_text(image, rows, list(likely), list(recent))
        except Exception:  # noqa: BLE001 — a failed read must not reach the GUI
            _log.exception("reading a picture being received failed")
        self.text_read.emit(key, got)


class OfflineEncodeWorker(QObject):
    """Encode a pre-rendered image to a WAV file off the GUI thread.

    Single-use.  Args (image, mode, sample rate, output path) are
    passed to ``__init__``; ``run`` does the work.  Writes 16-bit PCM
    mono at the caller-supplied sample rate, matching the format
    ``open-sstv-encode`` produces.

    The caller passes a fully composited ``PIL.Image`` — typically the
    output of ``TxPanel._compose_for_emit()`` (template + photo + QSO
    overlays) — so the exported WAV contains exactly what live TX
    would have transmitted.
    """

    #: ``(output_path, duration_s, mode)`` on a successful write.
    encode_complete = Signal(str, float, object)
    #: Surfaced as a status-bar message + optional QMessageBox.
    error = Signal(str)
    #: Always fired last, exactly once.
    finished = Signal()

    def __init__(
        self,
        image: PILImage | None = None,
        mode: Mode | None = None,
        sample_rate: int = 0,
        output_path: str = "",
    ) -> None:
        """All args optional so unit tests can drive ``encode_from_image`` directly."""
        super().__init__()
        self._image = image
        self._mode = mode
        self._sample_rate = sample_rate
        self._output_path = output_path

    @Slot()
    def run(self) -> None:
        """Encode the image passed at construction time."""
        if self._image is None or self._mode is None:
            self.error.emit("Encode worker started with no image or mode.")
            self.finished.emit()
            return
        self.encode_from_image(
            self._image, self._mode, self._sample_rate, self._output_path
        )

    @Slot(object, object, int, str)
    def encode_from_image(
        self,
        image: PILImage,
        mode: Mode,
        sample_rate: int,
        output_path: str,
    ) -> None:
        """Encode *image* in *mode* and write to *output_path*.

        Public so unit tests can drive the worker synchronously without
        going through ``thread.started``.  Production callers should
        use the ``__init__(image, mode, …)`` + ``thread.started → run``
        pattern, because PySide6 6.11's ``Q_ARG`` cannot marshal PIL
        images or StrEnum modes across a queued ``invokeMethod`` call.

        v0.6.14 audit UI-M5: like the decode worker, ``finished`` is
        emitted from a ``finally`` so no exception path can strand the
        owning thread.
        """
        try:
            self._encode(image, mode, sample_rate, output_path)
        except Exception as exc:  # noqa: BLE001 — PySSTV can raise generic exceptions
            _log.exception("offline encode raised")
            self.error.emit(f"Encode failed: {exc}")
        finally:
            self.finished.emit()

    def _encode(
        self,
        image: PILImage,
        mode: Mode,
        sample_rate: int,
        output_path: str,
    ) -> None:
        samples = encode(image, mode, sample_rate=sample_rate)

        out = Path(output_path)
        # Write to a sibling .tmp then atomically rename (same pattern as
        # config/store.py).  closeEvent falls back to thread.terminate()
        # if this worker doesn't finish in time; without the tmp+rename
        # the kill could land mid-writeframes and leave the user's chosen
        # path holding a truncated, unplayable WAV with no indication why.
        # With it, the final path either doesn't exist or is complete.
        tmp = out.with_name(out.name + ".tmp")
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            # H-4: pathlib.Path.open routes through Windows wide-char API,
            # so non-ASCII characters in *out* (emoji, accented chars,
            # CJK) survive even on non-UTF-8 locales.  See the matching
            # comment in MainWindow._on_export_to_audio_requested.
            with tmp.open("wb") as raw, wave.open(raw, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)  # 16-bit PCM
                wav.setframerate(sample_rate)
                wav.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
            tmp.replace(out)
        except OSError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass  # best-effort cleanup; the error below is what matters
            self.error.emit(f"Could not write WAV: {exc}")
            return

        duration_s = samples.size / sample_rate
        self.encode_complete.emit(str(out), float(duration_s), mode)


__all__ = ["OfflineDecodeWorker", "OfflineEncodeWorker"]
