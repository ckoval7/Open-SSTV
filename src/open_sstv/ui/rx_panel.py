# SPDX-License-Identifier: GPL-3.0-or-later
"""Receive panel widget.

Composes a start/stop capture button, the in-progress / most-recent
decoded image preview, a status label that shows the detected mode
and VIS code, and an ``ImageGalleryWidget`` strip of recent decodes.
Owns no threads, no audio, and no DSP — it just emits
``capture_requested(bool)`` (True to start, False to stop) and exposes
setters/slots the ``MainWindow`` calls in response to ``RxWorker``
signals.

The live FFT waterfall from the v1 plan is intentionally deferred to
Phase 3 polish — it's a display-only nicety that doesn't gate the
"images appearing from a live radio" milestone.

Signals
-------
capture_requested(bool):
    User clicked Start/Stop. ``True`` means "open the input stream and
    begin decoding"; ``False`` means "close the stream and stop".
clear_requested():
    User clicked Clear. The MainWindow resets the ``RxWorker`` so the
    decoder starts hunting for a fresh VIS.
decode_audio_file_requested():
    User clicked "Decode Audio".  The MainWindow handles the file
    picker and dispatches an offline-decode worker.  The decoded
    image lands in the gallery exactly like a live decode.
audio_file_dropped(str):
    User dropped a WAV or FLAC file on the panel.  Carries the local
    path; the MainWindow decodes it just like Decode Audio.
image_saved(PIL.Image.Image, Mode):
    User double-clicked a gallery thumbnail (or invoked Save As from
    the context menu). Wired by ``MainWindow`` to a ``QFileDialog``.
    Single-click on a thumbnail instead loads it into the main preview
    via ``_show_gallery_image`` — no save dialog, no disk round-trip.
rx_image_selected(PIL.Image.Image):
    User single-clicked a gallery thumbnail (or invoked *View* from the
    context menu). Wired by ``MainWindow`` to ``TxPanel.set_rx_image``
    so reply/exchange templates can render that image in the
    ``{rx_image}`` slot.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from open_sstv.core.modes import Mode
from open_sstv.ui.image_gallery import ImageGalleryWidget, _pil_to_pixmap
from open_sstv.ui.utils import scaled_pixmap_for
from open_sstv.ui.workers import RX_LISTENING

#: How long without a "still listening" heartbeat before the indicator
#: greys to a stalled state.  The heartbeat rides the ~1 s idle flush, so
#: ~2 missed beats means audio has actually stopped flowing.
_LISTEN_STALL_S: float = 2.6

#: File types a drop on the panel accepts, matching the Decode Audio picker.
_AUDIO_SUFFIXES: frozenset[str] = frozenset({".wav", ".flac"})

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage
    from PySide6.QtCore import QMimeData
    from PySide6.QtGui import QDragEnterEvent, QDropEvent


def _dropped_audio_path(mime: QMimeData) -> str | None:
    """Return the path of the one local audio file in ``mime``, else ``None``.

    Only one file decode runs at a time, so a multi-file drag is refused
    rather than decoding one file and silently ignoring the others.
    """
    urls = mime.urls()
    if len(urls) != 1 or not urls[0].isLocalFile():
        return None
    path = Path(urls[0].toLocalFile())
    if path.suffix.lower() not in _AUDIO_SUFFIXES or not path.is_file():
        return None
    return str(path)


class RxPanel(QWidget):
    """The receive half of the main window."""

    capture_requested = Signal(bool)
    clear_requested = Signal()
    #: User clicked "Decode Audio".  MainWindow runs the file picker
    #: + offline decode worker; result lands in this panel's gallery.
    decode_audio_file_requested = Signal()
    #: User dropped an audio file on the panel (local path).
    audio_file_dropped = Signal(str)
    image_saved = Signal(object, object)  # (PIL.Image, Mode)
    rx_image_selected = Signal(object)  # PIL.Image — for template {rx_image} slot
    #: v0.4: relay of the gallery's *Log QSO…* context action.
    #: MainWindow builds the draft and opens the capture dialog.
    log_qso_requested = Signal(object, object, int)  # (PIL.Image, Mode, gallery key)
    #: The user clicked a callsign read on the preview or in the line under
    #: it: the call to put in the QSO panel's ToCall.
    call_clicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # No child widget accepts drops, so Qt hands the panel drags over
        # the preview, buttons and gallery too.
        self.setAcceptDrops(True)

        self._capturing: bool = False
        self._current_mode: Mode | None = None
        self._current_pil_image: PILImage | None = None
        # Full-resolution source pixmap for the most recent decode.
        # ``resizeEvent`` scales from here rather than from the label's
        # already-scaled pixmap so the preview stays crisp on upscale.
        self._preview_source: QPixmap | None = None
        # Phase 5 (ML assist): the gallery key of the image in the preview
        # (None while a decode is in progress), and the text read on it.
        self._preview_key: int | None = None
        self._preview_text: object = None
        #: What has been read so far on the picture being received.
        self._live_text: object = None

        layout = QVBoxLayout(self)

        # --- Start/Stop + Clear row ---
        button_row = QHBoxLayout()
        self._start_btn = QPushButton("Start Capture")
        self._start_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._start_btn.clicked.connect(self._on_start_clicked)
        button_row.addWidget(self._start_btn)

        self._clear_btn = QPushButton("Clear")
        self._clear_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._clear_btn.clicked.connect(self.clear_requested.emit)
        button_row.addWidget(self._clear_btn)

        self._save_btn = QPushButton("Save Image")
        self._save_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._on_save_clicked)
        button_row.addWidget(self._save_btn)
        layout.addLayout(button_row)

        # --- Decode Audio button (offline decode) ---
        # On its own row beneath Start/Stop/Save so it doesn't crowd
        # the live-capture controls.  Always enabled — the user can
        # decode a file even while live capture is running (results
        # interleave in the same gallery, which is the right UX since
        # both produce decoded images and the source is unambiguous
        # from the gallery's per-thumb metadata).
        self._decode_audio_btn = QPushButton("Decode Audio")
        self._decode_audio_btn.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._decode_audio_btn.setToolTip(
            "Decode a WAV or FLAC file.\n"
            "You can also drop a file anywhere on this panel."
        )
        self._decode_audio_btn.clicked.connect(self.decode_audio_file_requested.emit)
        layout.addWidget(self._decode_audio_btn)

        # --- Current / most-recent decoded image ---
        self._preview = QLabel("No image decoded yet")
        self._preview.setMinimumSize(320, 240)
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._preview.setStyleSheet(
            "QLabel { border: 1px solid palette(mid); }"
        )
        layout.addWidget(self._preview, stretch=1)
        # A click on a call read on the preview sets ToCall.
        self._preview.setMouseTracking(True)
        self._preview.installEventFilter(self)

        # --- Station ID and text read on the image in the preview ---
        # Each callsign is a link: clicking it sets ToCall.
        self._read_label = QLabel("")
        self._read_label.setWordWrap(True)
        self._read_label.setTextFormat(Qt.TextFormat.RichText)
        self._read_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        self._read_label.setOpenExternalLinks(False)
        self._read_label.linkActivated.connect(self._on_call_link)
        self._read_label.setToolTip(
            "Click a callsign to copy it to ToCall.\n"
            "A ? marks an unclear character.\n"
            "Replace each ? in ToCall before logging."
        )
        self._read_label.setVisible(False)
        layout.addWidget(self._read_label)

        # --- Status line ---
        self._status = QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        # Activity-gated "Listening" animation (replaces the old ticking
        # "Xs buffered" count).  A fixed ~400 ms timer pulses the indicator
        # for smooth motion; each RX heartbeat refreshes ``_last_listen``,
        # and the timer greys the dot if no heartbeat arrives for
        # ``_LISTEN_STALL_S`` — so the motion tracks real audio flow.
        self._listening: bool = False
        self._listen_frame: int = 0
        self._last_listen: float = 0.0
        self._listen_timer = QTimer(self)
        self._listen_timer.setInterval(400)
        self._listen_timer.timeout.connect(self._advance_listen)

        # --- Gallery strip ---
        self._gallery = ImageGalleryWidget(self)
        self._gallery.image_activated.connect(self.image_saved.emit)
        # v0.2.7: single-click (and context-menu *View*) on a gallery
        # thumbnail loads that image into the main preview above so the
        # user can review older decodes at full size without first
        # saving them to disk.
        self._gallery.image_preview_requested.connect(self._show_gallery_image)
        self._gallery.log_qso_requested.connect(self.log_qso_requested)
        layout.addWidget(self._gallery)

    # === drag and drop ===

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        """Accept a drag that carries exactly one local WAV or FLAC file."""
        if _dropped_audio_path(event.mimeData()) is None:
            event.ignore()
            return
        # Copy, never Move: a Move could make the file manager delete the
        # source recording.
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        """Emit ``audio_file_dropped`` with the dropped file's path."""
        path = _dropped_audio_path(event.mimeData())
        if path is None:
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        self.audio_file_dropped.emit(path)

    # === public API used by MainWindow ===

    def save_current_image(self) -> None:
        """Trigger a save of the most recent decoded image (Ctrl+S)."""
        if self._current_pil_image is not None and self._current_mode is not None:
            self.image_saved.emit(self._current_pil_image, self._current_mode)

    def set_capturing(self, capturing: bool) -> None:
        """Toggle the Start/Stop button label and internal state.

        Called by ``MainWindow`` in response to ``InputStreamWorker``'s
        ``started``/``stopped`` signals so the UI reflects what the
        audio thread is actually doing, not just what we asked it for.
        OP2-03: re-enables the button here (disabled in ``_on_start_clicked``
        to prevent a double-click race that would request two audio streams).
        """
        self._capturing = capturing
        self._start_btn.setEnabled(True)
        self._start_btn.setText("Stop Capture" if capturing else "Start Capture")
        if capturing:
            self._start_listening()  # animate immediately, before the first beat
        else:
            self._stop_listening()

    def set_status(self, text: str) -> None:
        """Show a status message, or drive the listening animation.

        ``RX_LISTENING`` is a heartbeat sentinel (see workers.py), not text:
        it keeps the animation alive.  Any real message stops the animation
        and is shown verbatim.
        """
        if text == RX_LISTENING:
            self._tick_listening()
        else:
            self._set_status_text(text)

    # --- listening animation (activity-gated) -------------------------

    def _set_status_text(self, text: str) -> None:
        """Set a real status line, stopping any listening animation first."""
        self._stop_listening()
        self._status.setText(text)

    def _start_listening(self) -> None:
        self._listening = True
        self._listen_frame = 0
        self._last_listen = time.monotonic()  # grace period before "stalled"
        if not self._listen_timer.isActive():
            self._listen_timer.start()
        self._render_listen()

    def _tick_listening(self) -> None:
        """A heartbeat arrived — audio is still flowing."""
        self._last_listen = time.monotonic()
        if not self._listening:
            self._start_listening()

    def _stop_listening(self) -> None:
        self._listening = False
        self._listen_timer.stop()

    def _advance_listen(self) -> None:
        if not self._listening:
            self._listen_timer.stop()
            return
        self._listen_frame += 1
        self._render_listen()

    def _render_listen(self) -> None:
        stale = (time.monotonic() - self._last_listen) > _LISTEN_STALL_S
        if stale:
            # No heartbeat — audio flow stopped; freeze a grey dot.
            self._status.setText(
                '<span style="color:#9a9a9a">●</span>&nbsp; '
                "Listening — waiting for audio…"
            )
            return
        # Pulse the dot bright↔dim so motion reads without shifting layout.
        ramp = ["#1c7a54", "#2ec38a", "#57e0ad", "#2ec38a"]
        colour = ramp[self._listen_frame % len(ramp)]
        self._status.setText(
            f'<span style="color:{colour}">●</span>&nbsp; Listening…'
        )

    @Slot(object, int)
    def show_image_started(self, mode: Mode, vis_code: int) -> None:
        """Announce a detected VIS header in the status line."""
        self._current_mode = mode
        self._set_status_text(
            f"Decoding {mode.value} (VIS 0x{vis_code:02X})…"
        )

    @Slot(object, object, int, int, int)
    def show_image_progress(
        self,
        image: PILImage,
        mode: Mode,
        vis_code: int,
        lines_decoded: int,
        lines_total: int,
    ) -> None:
        """Update the preview with a partial in-progress image.

        Called each time the decoder produces new scan lines. The image
        is full-size with black rows for lines not yet decoded — the
        preview scales it down so partial decodes look natural.
        """
        self._preview_source = _pil_to_pixmap(image)
        self._set_preview_key(None)
        self._update_preview_pixmap()
        self._preview.setText("")
        pct = lines_decoded * 100 // lines_total if lines_total else 0
        self._set_status_text(
            f"Decoding {mode.value}… {lines_decoded}/{lines_total} lines ({pct}%)"
        )
        self._current_mode = mode

    @Slot(object, object, int)
    def show_image_complete(
        self, image: PILImage, mode: Mode, vis_code: int
    ) -> None:
        """Update the preview and add the image to the gallery.

        Called via queued connection from ``RxWorker.image_complete``,
        so the ``image`` argument is already a ``PIL.Image.Image``
        owned by this thread — safe to convert directly.
        """
        self._preview_source = _pil_to_pixmap(image)
        self._set_preview_key(self._gallery.add_image(image, mode))
        self._update_preview_pixmap()
        self._preview.setText("")
        self._set_status_text(
            f"Decoded {mode.value} ({image.width}×{image.height}, "
            f"VIS 0x{vis_code:02X})"
        )
        self._current_mode = mode
        self._current_pil_image = image
        self._save_btn.setEnabled(True)

    def latest_image_key(self) -> int:
        """The gallery key of the image ``show_image_complete`` added last."""
        return self._gallery.last_key

    def image_info(self, key: int | None) -> tuple[str | None, str | None, object]:
        """``(station-ID call, call from the text, PictureText)`` for gallery image ``key``."""
        return self._gallery.info(key)

    def set_station_call(self, key: int, call: str) -> None:
        """Record the trusted station-ID call sent with gallery image ``key``."""
        self._gallery.set_station_call(key, call)
        if key == self._preview_key:
            self._refresh_read_label()

    def set_picture_text(self, key: int, text: object, sender_call: str | None) -> None:
        """Record the ``PictureText`` read on gallery image ``key``; outline it
        on the preview when that image is shown."""
        self._gallery.set_text(key, text, sender_call)
        if key == self._preview_key:
            self._preview_text = text
            self._update_preview_pixmap()
            self._refresh_read_label()

    def set_live_text(self, text: object) -> None:
        """Set the ``PictureText`` read so far on the picture being received.

        Pass ``None`` to clear it. The text is outlined and listed only
        while the live picture is on the preview.
        """
        self._live_text = text
        if self._preview_key is None:
            self._preview_text = text
            self._update_preview_pixmap()
            self._refresh_read_label()

    def _set_preview_key(self, key: int | None) -> None:
        self._preview_key = key
        self._preview_text = self._live_text if key is None else self._gallery.info(key)[2]
        self._refresh_read_label()

    def _refresh_read_label(self) -> None:
        id_call, _, text = self._gallery.info(self._preview_key)
        live = self._preview_key is None
        if live:
            text = self._live_text
        parts = []
        if id_call:
            parts.append(f"Station ID: <b>{_call_link(id_call)}</b>")
        lines = [r.marked for r in getattr(text, "shown", ())]
        if lines:
            label = "Text so far: " if live else "Text: "
            parts.append(label + " · ".join(_link_calls(t) for t in lines))
        self._read_label.setText(" &nbsp;·&nbsp; ".join(parts))
        self._read_label.setVisible(bool(parts))

    def resizeEvent(self, event) -> None:  # noqa: N802 — Qt API
        """Rescale the preview when the panel resizes.

        Always scales from ``_preview_source`` (the original full-res
        pixmap) rather than from the label's already-scaled copy, so
        repeated resizes don't accumulate blur on upscale.
        """
        super().resizeEvent(event)
        self._update_preview_pixmap()

    def _update_preview_pixmap(self) -> None:
        if self._preview_source is None or self._preview_source.isNull():
            return
        # v0.6.14 audit: scale at device pixels so HiDPI isn't blurry.
        scaled = scaled_pixmap_for(self._preview_source, self._preview)
        reads = getattr(self._preview_text, "shown", ())
        if reads:
            _outline_text(scaled, self._preview_source.width(), reads)
        self._preview.setPixmap(scaled)

    @Slot(str)
    def _on_call_link(self, href: str) -> None:
        if href.startswith("call:"):
            self.call_clicked.emit(href[5:])

    def _source_point(self, pos: QPoint) -> tuple[float, float] | None:
        """A point on the preview label, in the shown image's pixels."""
        pm = self._preview.pixmap()
        if pm is None or pm.isNull() or self._preview_source is None:
            return None
        dpr = pm.devicePixelRatio() or 1.0
        w, h = pm.width() / dpr, pm.height() / dpr
        rect = self._preview.contentsRect()
        x0 = rect.x() + (rect.width() - w) / 2
        y0 = rect.y() + (rect.height() - h) / 2
        k = self._preview_source.width() / w if w else 0.0
        return (pos.x() - x0) * k, (pos.y() - y0) * k

    def call_at(self, x: float, y: float) -> str | None:
        """The callsign read at image pixel ``(x, y)`` on the preview, if any."""
        for r in getattr(self._preview_text, "shown", ()):
            bx0, by0, bx1, by1 = r.box
            if bx0 <= x < bx1 and by0 <= y < by1:
                if by1 - by0 > bx1 - bx0:  # Use click height for columns.
                    return _call_in(r.marked, (y - by0) / max(1, by1 - by0))
                return _call_in(r.marked, (x - bx0) / max(1, bx1 - bx0))
        return None

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 — Qt API
        if obj is self._preview and event.type() in (
            QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease
        ):
            pt = self._source_point(event.position().toPoint())
            call = self.call_at(*pt) if pt is not None else None
            if event.type() == QEvent.Type.MouseMove:
                if call:
                    self._preview.setCursor(Qt.CursorShape.PointingHandCursor)
                    fix = "\nReplace each ? before logging." if "?" in call else ""
                    self._preview.setToolTip(f"Click to copy {call} to ToCall.{fix}")
                else:
                    self._preview.unsetCursor()
                    self._preview.setToolTip("")
            elif call and event.button() == Qt.MouseButton.LeftButton:
                self.call_clicked.emit(call)
                return True
        return super().eventFilter(obj, event)

    @Slot(object, object)
    def _show_gallery_image(self, image: PILImage, mode: Mode) -> None:
        """Load a gallery thumbnail into the main preview (v0.2.7).

        Wired to ``ImageGalleryWidget.image_preview_requested`` so a
        single-click (or context-menu *View*) on an older decode swaps
        the big preview pixmap and rebinds the "current image" fields.
        Rebinding ``_current_pil_image`` / ``_current_mode`` means
        ``Save Image`` and ``Ctrl+S`` act on the image the user is
        actually looking at — if they just clicked a thumb to inspect
        it, Save saves that one, not whatever was most-recently decoded.

        ``mode`` may arrive as a plain ``str`` because Qt unwraps
        ``StrEnum`` when storing/retrieving via ``QStandardItem.data()``
        in the gallery.  Same coercion pattern as
        ``MainWindow._on_rx_image_saved``.

        Note: a live in-progress decode will clobber the preview on the
        next ``show_image_progress`` tick. That's intentional — the
        latest data should always win when capture is active — and the
        user will typically pause capture before browsing history.
        """
        # Re-hydrate StrEnum if Qt flattened it to a bare string.
        mode_enum = mode if isinstance(mode, Mode) else Mode(str(mode))
        self._preview_source = _pil_to_pixmap(image)
        self._set_preview_key(self._gallery.active_key)
        self._update_preview_pixmap()
        self._preview.setText("")
        self._current_mode = mode_enum
        self._current_pil_image = image
        self._save_btn.setEnabled(True)
        self._set_status_text(
            f"Viewing {mode_enum.value} ({image.width}×{image.height})"
        )
        # Selecting a thumbnail also pins it as the active "RX image" for
        # reply/exchange templates so {rx_image} resolves to what the user
        # is looking at, not the most recent decode.
        self.rx_image_selected.emit(image)

    # === private slots ===

    @Slot()
    def _on_start_clicked(self) -> None:
        # Toggle: if we're currently capturing, request stop; otherwise start.
        # OP2-03: disable immediately so a double-click between this emission
        # and the audio_worker.started→set_capturing(True) callback can't
        # queue a second start request.
        self._start_btn.setEnabled(False)
        self.capture_requested.emit(not self._capturing)

    @Slot()
    def _on_save_clicked(self) -> None:
        if self._current_pil_image is not None and self._current_mode is not None:
            self.image_saved.emit(self._current_pil_image, self._current_mode)


__all__ = ["RxPanel"]


def _html_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _call_link(call: str) -> str:
    return f'<a href="call:{_html_escape(call)}">{_html_escape(call)}</a>'


def _link_calls(text: str) -> str:
    """``text`` as HTML, each callsign in it (``callsign.call_words``) a ``call:`` link."""
    from open_sstv.core import callsign  # noqa: PLC0415

    calls = {pos for pos, _ in callsign.call_words(text)}
    out, pos = [], 0
    for w in text.split(" "):
        out.append(_call_link(w) if pos in calls else _html_escape(w))
        pos += len(w) + 1
    return " ".join(out)


def _call_in(text: str, frac: float) -> str | None:
    """The callsign in a read line nearest ``frac`` (0 at its left edge, 1
    at its right), by character position; ``None`` when it has none."""
    from open_sstv.core import callsign  # noqa: PLC0415

    n = max(1, len(text))
    found = [(abs((pos + len(w) / 2) / n - frac), w) for pos, w in callsign.call_words(text)]
    return min(found)[1] if found else None


def _place_tags(
    boxes: list[QRect], sizes: list[QSize], area: QSize, gap: int = 1
) -> list[QRect | None]:
    """A place for each box's label such that no two labels overlap.

    Each label touches its own box and stays inside ``area`` where it fits.
    Of the free places, the one covering the least of any box wins; ties go
    to above, below, right, then left. ``None`` when every place is taken.
    """
    placed: list[QRect] = []
    out: list[QRect | None] = []
    for box, size in zip(boxes, sizes, strict=True):
        w, h = size.width(), size.height()
        x0, y0 = box.x(), box.y()
        x1, y1 = x0 + box.width(), y0 + box.height()
        spots = [(x0, y0 - h), (x0, y1), (x1, y0), (x0 - w, y0)]
        step = max(1, h // 2)
        spots += [(x, y) for x in range(x0 - w, x1 + 1, step) for y in (y0 - h, y1)]
        spots += [(x, y) for y in range(y0 - h, y1 + 1, step) for x in (x1, x0 - w, x0)]
        best: QRect | None = None
        least = 0
        for x, y in spots:
            tag = QRect(
                max(0, min(x, area.width() - w)), max(0, min(y, area.height() - h)), w, h
            )
            if any(tag.adjusted(-gap, -gap, gap, gap).intersects(t) for t in placed):
                continue
            hidden = 0
            for b in boxes:
                part = tag.intersected(b)
                if not part.isEmpty():
                    hidden += part.width() * part.height()
            if best is None or hidden < least:
                best, least = tag, hidden
            if least == 0:
                break
        if best is not None:
            placed.append(best)
        out.append(best)
    return out


def _outline_text(pixmap: QPixmap, source_width: int, reads: object) -> None:
    """Outline each text line read on the preview, with its reading beside it.

    ``pixmap`` is the scaled preview (device pixels); the reads' boxes are
    in the source image's pixels, ``source_width`` wide. Drawn on the
    preview only: saved and transmitted images stay as received.
    """
    if source_width <= 0:
        return
    k = pixmap.width() / source_width
    dpr = pixmap.devicePixelRatio()
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(painter.font())
        font.setPixelSize(max(10, round(11 * dpr)))
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        sure, unsure = QColor(80, 220, 120), QColor(240, 180, 60)
        pad = round(3 * dpr)
        tag_h = metrics.height() + round(2 * dpr)
        lines = []
        for r in reads:  # type: ignore[attr-defined]
            label = getattr(r, "marked", r.text)
            x0, y0, x1, y1 = (round(v * k) for v in r.box)
            # Amber for a line with characters the reader was unsure of.
            lines.append((label, unsure if "?" in label else sure, QRect(x0, y0, x1 - x0, y1 - y0)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for _, colour, box in lines:
            painter.setPen(QPen(colour, max(1.0, 1.5 * dpr)))
            painter.drawRect(box)
        tags = _place_tags(
            [box for *_, box in lines],
            [QSize(metrics.horizontalAdvance(label) + 2 * pad, tag_h) for label, *_ in lines],
            pixmap.size(),
            gap=max(1, round(dpr)),
        )
        for (label, colour, _), tag in zip(lines, tags, strict=True):
            if tag is None:
                continue
            painter.fillRect(tag, QColor(0, 0, 0, 170))
            painter.setPen(colour)
            painter.drawText(tag.x() + pad, tag.y() + metrics.ascent() + round(dpr), label)
    finally:
        painter.end()
