# SPDX-License-Identifier: GPL-3.0-or-later
"""Decoded image gallery widget.

A horizontal strip of thumbnails showing the most recent N decoded SSTV
images. New images are prepended so the newest decode is always
left-most. Listens to nothing directly — the parent panel calls
``add_image`` in response to ``RxWorker.image_complete``.

Interaction model:

* Single-click: fires ``image_preview_requested(PIL.Image, Mode)`` so
  the parent panel can swap its main preview to the clicked image —
  lets the user review older decodes at full size without having to
  save them to disk first (v0.2.7).
* Double-click: fires ``image_activated(PIL.Image, Mode)`` for the
  parent to surface in a save dialog.
* Right-click to choose *View*, *Save As…*, *Copy to Clipboard*, or
  *Log QSO…*. *Deep Decode* is available when the recording exists.
"""
from __future__ import annotations

import io
import logging
import shutil
import tempfile
import wave
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image as PILImageModule
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QApplication, QListView, QMenu

from open_sstv.core.modes import Mode
from open_sstv.ui.utils import pil_to_pixmap as _pil_to_pixmap
from open_sstv.ui.utils import pil_to_qimage as _pil_to_qimage

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

_log = logging.getLogger(__name__)

#: Thumbnail size in pixels. 160×120 preserves 4:3 Robot 36 proportions
#: at a size that fits several thumbnails across a 640 px window without
#: crowding the rest of the panel.
_THUMB_SIZE = QSize(160, 120)

#: How many images to keep in the gallery before dropping the oldest.
#: 20 is enough for a casual listening session without growing memory
#: forever when an auto-decode loop runs overnight.
_MAX_IMAGES: int = 20

#: Qt user-data roles.
#: _IMAGE_PATH_ROLE stores the on-disk temp path (str) when disk persistence
#: is available; None when running in in-memory fallback mode.
#: _PIL_IMAGE_ROLE stores the PIL Image directly in fallback mode.
_IMAGE_PATH_ROLE = Qt.ItemDataRole.UserRole + 1
_MODE_ROLE = Qt.ItemDataRole.UserRole + 2
_PIL_IMAGE_ROLE = Qt.ItemDataRole.UserRole + 3
#: Phase 5 (ML assist): a key per thumbnail, so results that arrive after
#: the image (station IDs, text reading) find it; the trusted station-ID
#: callsign; the ``PictureText`` read on it; and the sender's call that
#: text gives.
_KEY_ROLE = Qt.ItemDataRole.UserRole + 4
_STATION_CALL_ROLE = Qt.ItemDataRole.UserRole + 5
_TEXT_ROLE = Qt.ItemDataRole.UserRole + 6
_TEXT_CALL_ROLE = Qt.ItemDataRole.UserRole + 7
#: The recording behind the image (a path), and whether the gallery wrote
#: it into its temp directory (and so deletes it with the image).
_RECORDING_ROLE = Qt.ItemDataRole.UserRole + 8
_OWN_RECORDING_ROLE = Qt.ItemDataRole.UserRole + 9

#: Context-menu label of the action that decodes an image's recording again.
DEEP_DECODE = "Deep Decode"


class ImageGalleryWidget(QListView):
    """Horizontal thumbnail strip for decoded SSTV images.

    Normally persists decoded images to a per-instance temp directory so
    large PIL Image objects are released from memory immediately after the
    thumbnail is rendered. If temp directory creation fails (full disk,
    permission denied), falls back to keeping PIL images in Qt item data —
    the same behaviour as before v0.1.5, with a logged warning.
    """

    image_activated = Signal(object, object)  # (PIL.Image, Mode) — save dialog
    #: v0.2.7: emitted on single-click (or context-menu *View*) so the
    #: parent panel can swap its main preview to the clicked thumbnail.
    #: Lets the user review prior decodes at full size without the
    #: previous save-and-reopen dance.
    image_preview_requested = Signal(object, object)  # (PIL.Image, Mode)
    #: v0.4: context-menu *Log QSO…* — the deliberate logging path for
    #: monitoring stations.  Relayed up to MainWindow, which opens the
    #: pre-filled capture dialog for this image.  The int is the image's
    #: key (``add_image``), for the callsign read with it.
    log_qso_requested = Signal(object, object, int)  # (PIL.Image, Mode, key)
    #: Emits the recording path when the user selects Deep Decode.
    deep_decode_requested = Signal(str)

    def __init__(self, parent: QListView | None = None) -> None:
        super().__init__(parent)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setIconSize(_THUMB_SIZE)
        self.setSpacing(6)
        # Reserve enough vertical room for the thumbnail plus the mode
        # label Qt auto-renders underneath it.
        self.setMinimumHeight(_THUMB_SIZE.height() + 40)
        self.setUniformItemSizes(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

        self._model = QStandardItemModel(self)
        self.setModel(self._model)
        self.clicked.connect(self._on_clicked)
        self.doubleClicked.connect(self._on_double_clicked)
        self.customContextMenuRequested.connect(self._on_context_menu)

        # Try to create a per-instance temp directory for disk-backed storage.
        # On failure, _tmpdir is None and we fall back to in-memory PIL images.
        # OP-21: cleanup is wired to QCoreApplication.aboutToQuit (scoped to
        # the app lifetime) instead of atexit (scoped to the interpreter).
        # This avoids accumulating one atexit callback per widget instance
        # in long test sessions, and runs cleanup at the proper moment in
        # Qt's shutdown sequence.
        self._tmpdir: str | None = None
        # OP2-04: monotonic counter for temp-file names so memory-address
        # reuse after GC can't make two gallery entries point at the same file.
        self._image_counter: int = 0
        #: Key of the image last added; of the one last shown in the preview.
        self._next_key: int = 0
        self.active_key: int | None = None
        try:
            self._tmpdir = tempfile.mkdtemp(prefix="open-sstv-gallery-")
            app = QApplication.instance()
            if app is not None:
                app.aboutToQuit.connect(self._cleanup_tmpdir)
        except OSError:
            _log.warning(
                "Could not create gallery temp directory — "
                "decoded images will be kept in memory instead.",
                exc_info=True,
            )

    def _cleanup_tmpdir(self) -> None:
        """Remove the temp directory on process exit (atexit callback)."""
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def add_image(self, image: PILImage, mode: Mode) -> int:
        """Prepend a freshly decoded image to the gallery strip; return its key.

        The key identifies the image for ``set_station_call``, ``set_text``
        and ``info``.

        When a temp directory is available, the PIL image is written to
        disk immediately and the in-memory object can be released by the
        caller. In fallback mode the PIL image is kept in the item's
        user data. Either way, oldest entries beyond ``_MAX_IMAGES`` are
        cleaned up (temp file deleted if applicable) before the item is
        removed from the model.
        """
        pixmap = _pil_to_pixmap(image).scaled(
            _THUMB_SIZE,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        item = QStandardItem(QIcon(pixmap), mode.value)
        item.setEditable(False)
        item.setData(mode, _MODE_ROLE)
        key = self._next_key
        self._next_key += 1
        item.setData(key, _KEY_ROLE)

        if self._tmpdir is not None:
            img_path = Path(self._tmpdir) / f"img_{self._image_counter}.png"
            self._image_counter += 1
            try:
                image.save(str(img_path))
                item.setData(str(img_path), _IMAGE_PATH_ROLE)
            except OSError:
                _log.warning("Could not save gallery image to disk; keeping in memory.", exc_info=True)
                item.setData(image, _PIL_IMAGE_ROLE)
        else:
            # In-memory fallback: store PIL image directly on the item.
            item.setData(image, _PIL_IMAGE_ROLE)

        self._model.insertRow(0, item)

        while self._model.rowCount() > _MAX_IMAGES:
            last_row = self._model.rowCount() - 1
            evicted = self._model.item(last_row)
            if evicted is not None:
                old_path = evicted.data(_IMAGE_PATH_ROLE)
                if old_path:
                    Path(old_path).unlink(missing_ok=True)
                _drop_recording(evicted)
                # In the in-memory fallback path the PIL image lives in
                # the item's data; ``removeRow`` should drop the QStandardItem
                # but Qt's PyObject ownership across the C++ boundary has bit
                # us before — explicitly null the role so the PIL handle is
                # released even if a stray Python reference (e.g. a slot
                # closure) still holds the item itself.
                evicted.setData(None, _PIL_IMAGE_ROLE)
                evicted.setData(None, _TEXT_ROLE)
            self._model.removeRow(last_row)
        self.active_key = key
        return key

    # --- what was read with each image (phase 5, ML assist) ---

    @property
    def last_key(self) -> int:
        """The key ``add_image`` returned last (-1 before the first image)."""
        return self._next_key - 1

    def _item(self, key: int) -> QStandardItem | None:
        for row in range(self._model.rowCount()):
            item = self._model.item(row)
            if item is not None and item.data(_KEY_ROLE) == key:
                return item
        return None

    def set_station_call(self, key: int, call: str) -> None:
        """Record the trusted station-ID callsign sent with image ``key``."""
        item = self._item(key)
        if item is not None:
            item.setData(call, _STATION_CALL_ROLE)
            self._relabel(item)

    def set_text(self, key: int, text: object, sender_call: str | None) -> None:
        """Record the ``PictureText`` read on image ``key``, and the sender's
        call it gives (``PictureText.sender_call``) or ``None``."""
        item = self._item(key)
        if item is not None:
            item.setData(text, _TEXT_ROLE)
            item.setData(sender_call, _TEXT_CALL_ROLE)
            self._relabel(item)

    def set_recording(self, key: int, audio: object, sample_rate: int) -> None:
        """Attach a temporary 16-bit WAV to a gallery image for Deep Decode.

        Args:
            key: Gallery image key.
            audio: Audio samples in the range [-1, 1].
            sample_rate: Sample rate in Hz.

        Raises:
            OSError: If a temporary recording cannot be removed.
        """
        item = self._item(key)
        if item is None or self._tmpdir is None:
            return
        arr = np.asarray(audio, dtype=np.float64).ravel()
        if arr.size == 0 or sample_rate <= 0:
            return
        path = Path(self._tmpdir) / f"rec_{self._image_counter}.wav"
        self._image_counter += 1
        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes((np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())
            path.write_bytes(buf.getvalue())
        except OSError:
            _log.warning("Could not keep the recording of a gallery image.", exc_info=True)
            path.unlink(missing_ok=True)
            return
        _drop_recording(item)
        item.setData(str(path), _RECORDING_ROLE)
        item.setData(True, _OWN_RECORDING_ROLE)

    def set_recording_file(self, key: int, path: str | Path) -> None:
        """Link a saved recording to a gallery image and preserve the file on removal.

        Args:
            key: Gallery image key.
            path: Path to the saved audio file.

        Raises:
            OSError: If a temporary recording cannot be removed.
        """
        item = self._item(key)
        if item is not None:
            _drop_recording(item)
            item.setData(str(path), _RECORDING_ROLE)
            item.setData(False, _OWN_RECORDING_ROLE)

    def recording(self, key: int | None) -> str | None:
        """Look up the recording for a gallery image.

        Args:
            key: Gallery image key or ``None``.

        Returns:
            The file path as a string, or ``None`` if no recording is available.
        """
        item = None if key is None else self._item(key)
        return None if item is None else _recording_of(item)

    def info(self, key: int | None) -> tuple[str | None, str | None, object]:
        """``(station-ID call, call from the text, PictureText)`` for image ``key``.

        Each is ``None`` when unknown, and all are for an evicted image.
        """
        item = None if key is None else self._item(key)
        if item is None:
            return None, None, None
        return (item.data(_STATION_CALL_ROLE) or None, item.data(_TEXT_CALL_ROLE) or None,
                item.data(_TEXT_ROLE))

    def _relabel(self, item: QStandardItem) -> None:
        """Show the call under the mode, and the ID and text in the tooltip.

        A trusted station ID wins over a call from the text.
        """
        mode = self._coerce_mode(item.data(_MODE_ROLE))
        id_call, text_call, text = (item.data(_STATION_CALL_ROLE), item.data(_TEXT_CALL_ROLE),
                                    item.data(_TEXT_ROLE))
        call = id_call or text_call
        item.setText(f"{mode.value if mode else ''}\n{call}" if call else
                     (mode.value if mode else ""))
        tips = []
        if id_call:
            tips.append(f"Station ID: {id_call}")
        summary = text.summary() if hasattr(text, "summary") else ""
        if summary:
            tips.append(f"Text: {summary}")
        item.setToolTip("\n".join(tips))

    def clear(self) -> None:
        # Delete all temp files before clearing the model.
        for row in range(self._model.rowCount()):
            item = self._model.item(row)
            if item is not None:
                old_path = item.data(_IMAGE_PATH_ROLE)
                if old_path:
                    Path(old_path).unlink(missing_ok=True)
                _drop_recording(item)
                # Symmetric with the eviction path: drop the in-memory PIL
                # ref before model.clear() so the handle is gone even if
                # something else still references the item.
                item.setData(None, _PIL_IMAGE_ROLE)
        self._model.clear()

    def count(self) -> int:
        return self._model.rowCount()

    @staticmethod
    def _coerce_mode(mode: object) -> Mode | None:
        """Rehydrate a ``Mode`` from Qt item data.

        Qt's ``QStandardItem.setData`` flattens ``StrEnum`` values to
        plain ``str``, so ``item.data(_MODE_ROLE)`` returns ``"robot_36"``
        rather than ``Mode.ROBOT_36``.  Coerce back here so every signal
        this widget emits carries a real ``Mode`` — consumers shouldn't
        have to know about Qt's unwrapping quirk.  Returns ``None`` if
        the stored value isn't a recognised mode (defensive — should
        never happen in practice).
        """
        if mode is None:
            return None
        if isinstance(mode, Mode):
            return mode
        try:
            return Mode(str(mode))
        except ValueError:
            return None

    def _on_clicked(self, index) -> None:
        """Single-click: surface the thumbnail in the parent's main preview.

        Emits ``image_preview_requested`` so ``RxPanel`` can swap the
        large preview pixmap to the clicked image (v0.2.7).  Double-click
        still routes to ``image_activated`` → save dialog; the two
        signals are intentionally distinct so a user who just wants to
        look at an older decode doesn't get a save dialog in their face.
        """
        item = self._model.itemFromIndex(index)
        if item is None:
            return
        image = _load_item_image(item)
        mode = self._coerce_mode(item.data(_MODE_ROLE))
        if image is not None and mode is not None:
            self.active_key = item.data(_KEY_ROLE)
            self.image_preview_requested.emit(image, mode)

    def _on_double_clicked(self, index) -> None:
        item = self._model.itemFromIndex(index)
        if item is None:
            return
        image = _load_item_image(item)
        mode = self._coerce_mode(item.data(_MODE_ROLE))
        if image is not None and mode is not None:
            self.image_activated.emit(image, mode)

    def _on_context_menu(self, pos) -> None:
        index = self.indexAt(pos)
        if not index.isValid():
            return
        item = self._model.itemFromIndex(index)
        if item is None:
            return
        if self._coerce_mode(item.data(_MODE_ROLE)) is None:
            return

        menu = QMenu(self)
        # v0.2.7: *View* mirrors the single-click behaviour so the
        # interaction is discoverable via the context menu too.  Kept
        # as the first entry because "look at it" is the most common
        # intent after "what images do I have?".
        menu.addAction("View")
        menu.addAction("Save As\u2026")
        menu.addAction("Copy to Clipboard")
        menu.addSeparator()
        # v0.4: log this decode as a QSO.  Lives on the gallery (not
        # only the completion dialog) because on a busy calling
        # frequency most decodes are third-party traffic \u2014 operators
        # monitor freely, then log just the exchange that was theirs.
        menu.addAction("Log QSO\u2026")
        if _recording_of(item) is not None:
            # Decode the image's recording again with the slower search
            # Decode Audio uses: lost sync, a missed VIS, a fade.
            menu.addAction(DEEP_DECODE)
        action = menu.exec(self.mapToGlobal(pos))
        if action is not None:
            self._dispatch_context_action(item, action.text())

    def _dispatch_context_action(
        self, item: QStandardItem, label: str
    ) -> None:
        """Run a context-menu action on ``item``.

        Extracted from ``_on_context_menu`` so the action handling is
        testable without having to drive a live ``QMenu`` — monkey-
        patching ``QMenu.exec`` at the Python level doesn't replace the
        C++-backed slot, so tests call this helper directly with the
        desired action label.
        """
        mode = self._coerce_mode(item.data(_MODE_ROLE))
        if mode is None:
            return
        if label == DEEP_DECODE:
            path = _recording_of(item)
            if path is not None:
                self.deep_decode_requested.emit(path)
            return
        image = _load_item_image(item)
        if image is None:
            return
        if label == "View":
            self.active_key = item.data(_KEY_ROLE)
            self.image_preview_requested.emit(image, mode)
        elif label.startswith("Save As"):
            self.image_activated.emit(image, mode)
        elif label == "Copy to Clipboard":
            # setImage, NOT setPixmap: a QPixmap on the clipboard is a
            # pasteboard promise that requires a living QGuiApplication
            # to honour. If the app quits while the promise is pending,
            # Qt warns ("Cannot keep promise…") and teardown can
            # segfault. QImage data is self-contained.
            QApplication.clipboard().setImage(_pil_to_qimage(image))
        elif label.startswith("Log QSO"):
            key = item.data(_KEY_ROLE)
            self.log_qso_requested.emit(image, mode, -1 if key is None else int(key))


def _recording_of(item: QStandardItem) -> str | None:
    """Check for a recording on disk for a gallery item.

    Args:
        item: Gallery item to check.

    Returns:
        The file path as a string, or ``None`` if no recording is available.
    """
    path = item.data(_RECORDING_ROLE)
    return str(path) if path and Path(path).exists() else None


def _drop_recording(item: QStandardItem) -> None:
    """Detach the recording and delete the file only if it is temporary.

    Args:
        item: Gallery item to update.

    Raises:
        OSError: If a temporary recording cannot be removed.
    """
    path = item.data(_RECORDING_ROLE)
    if path and item.data(_OWN_RECORDING_ROLE):
        Path(path).unlink(missing_ok=True)
    item.setData(None, _RECORDING_ROLE)
    item.setData(None, _OWN_RECORDING_ROLE)


def _load_item_image(item: QStandardItem) -> PILImage | None:
    """Load the PIL Image for a gallery item.

    Tries the on-disk path first (disk-backed mode); falls back to the
    in-memory PIL image stored directly on the item (fallback mode).
    """
    path_str = item.data(_IMAGE_PATH_ROLE)
    if path_str:
        path = Path(path_str)
        if path.exists():
            return PILImageModule.open(path).copy()  # .copy() detaches from file handle
        return None
    # Fallback: PIL image stored directly in item data.
    return item.data(_PIL_IMAGE_ROLE)  # type: ignore[return-value]


__all__ = ["DEEP_DECODE", "ImageGalleryWidget"]
