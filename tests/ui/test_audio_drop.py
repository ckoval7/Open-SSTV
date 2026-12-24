# SPDX-License-Identifier: GPL-3.0-or-later
"""Drag-and-drop of audio files onto the RX panel.

Drags go through the top-level ``QWindow``, as they do from the window
system, so these tests also cover Qt routing a drag over a child widget
(preview, gallery) up to the panel.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QApplication, QWidget
from scipy.io import wavfile

from open_sstv.config.schema import AppConfig
from open_sstv.core.encoder import DEFAULT_SAMPLE_RATE, encode
from open_sstv.core.modes import Mode
from open_sstv.radio.base import ManualRig
from open_sstv.ui.main_window import MainWindow
from open_sstv.ui.rx_panel import RxPanel

pytestmark = pytest.mark.gui


def _drop(target: QWidget, *urls: QUrl) -> bool:
    """Drag ``urls`` over the middle of ``target`` and drop; was it accepted?"""
    top = target.window()
    mime = QMimeData()
    mime.setUrls(list(urls))
    pos: QPoint = target.mapTo(top, target.rect().center())
    args = (
        Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    enter = QDragEnterEvent(pos, *args)
    QApplication.sendEvent(top.windowHandle(), enter)
    if not enter.isAccepted():
        return False
    drop = QDropEvent(QPointF(pos), *args)
    QApplication.sendEvent(top.windowHandle(), drop)
    assert drop.dropAction() == Qt.DropAction.CopyAction
    return drop.isAccepted()


@pytest.fixture
def panel(qtbot) -> RxPanel:
    p = RxPanel()
    qtbot.addWidget(p)
    with qtbot.waitExposed(p):
        p.show()
    return p


@pytest.mark.parametrize("child", ["_preview", "_gallery", "_decode_audio_btn"])
@pytest.mark.parametrize("name", ["rx.wav", "RX 1.WAV", "rx.flac"])
def test_audio_drop_emits_path(
    panel: RxPanel, tmp_path: Path, child: str, name: str
) -> None:
    path = tmp_path / name
    path.touch()
    got: list[str] = []
    panel.audio_file_dropped.connect(got.append)
    assert _drop(getattr(panel, child), QUrl.fromLocalFile(str(path)))
    assert [Path(p) for p in got] == [path]


def test_other_drops_are_refused(panel: RxPanel, tmp_path: Path) -> None:
    wav, wav2, png = (tmp_path / n for n in ("a.wav", "b.wav", "c.png"))
    for p in (wav, wav2, png):
        p.touch()
    folder = tmp_path / "folder.wav"
    folder.mkdir()
    got: list[str] = []
    panel.audio_file_dropped.connect(got.append)

    def local(p: Path) -> QUrl:
        return QUrl.fromLocalFile(str(p))

    assert not _drop(panel._preview, local(png))
    assert not _drop(panel._preview, local(folder))
    assert not _drop(panel._preview, local(tmp_path / "missing.wav"))
    assert not _drop(panel._preview, local(wav), local(wav2))
    assert not _drop(panel._preview, QUrl("https://example.com/a.wav"))
    assert not _drop(panel._preview)
    assert got == []


@pytest.fixture
def window(qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MainWindow:
    monkeypatch.setattr("open_sstv.ui.workers.output_stream.play_blocking", MagicMock())
    monkeypatch.setattr("open_sstv.ui.workers.output_stream.stop", MagicMock())
    cfg = AppConfig(first_launch_seen=True, check_for_updates=False)
    cfg.logbook_db_path = str(tmp_path / "logbook.db")
    cfg.images_save_dir = str(tmp_path / "images")
    monkeypatch.setattr("open_sstv.ui.main_window.load_config", lambda: cfg)
    w = MainWindow(rig=ManualRig())
    qtbot.addWidget(w)
    with qtbot.waitExposed(w):
        w.show()
    return w


def test_dropped_wav_is_decoded_into_the_gallery(
    window: MainWindow, qtbot, tmp_path: Path
) -> None:
    path = tmp_path / "rx.wav"
    samples = encode(Image.new("RGB", (320, 240), (200, 60, 30)), Mode.ROBOT_36)
    wavfile.write(path, DEFAULT_SAMPLE_RATE, np.asarray(samples))
    panel = window._rx_panel

    assert _drop(panel._preview, QUrl.fromLocalFile(str(path)))
    assert window._offline_decode_source == path
    qtbot.waitUntil(lambda: window._offline_decode_thread is None, timeout=60_000)
    assert panel._gallery.model().rowCount() == 1
    assert panel._current_mode == Mode.ROBOT_36


def test_drop_during_a_decode_is_not_started(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "rx.wav"
    path.touch()
    start = MagicMock()
    monkeypatch.setattr(window, "_start_offline_decode", start)
    window._offline_decode_thread = MagicMock()
    try:
        _drop(window._rx_panel._preview, QUrl.fromLocalFile(str(path)))
    finally:
        window._offline_decode_thread = None
    start.assert_not_called()
    assert "already in progress" in window.statusBar().currentMessage()
