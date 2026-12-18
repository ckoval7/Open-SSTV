# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 5 (ML assist) in the GUI: text read on received images, station
IDs in the gallery, and both offered as the callsign in the log form."""
from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from open_sstv.config.schema import AppConfig
from open_sstv.core.deep_search import DeepImage
from open_sstv.core.modes import Mode
from open_sstv.core.station_id import StationId
from open_sstv.logbook.model import QSO
from open_sstv.ml import textnet
from open_sstv.ml.text_reading import PictureText
from open_sstv.radio.base import ManualRig
from open_sstv.ui.image_gallery import ImageGalleryWidget
from open_sstv.ui.log_qso_dialog import LogQsoDialog
from open_sstv.ui.main_window import MainWindow
from open_sstv.ui.offline_workers import OfflineDecodeWorker, TextReadWorker
from open_sstv.ui.rx_panel import RxPanel

pytestmark = pytest.mark.gui
needs_weights = pytest.mark.skipif(textnet.load_weights() is None, reason="TextNet weights missing")


def _text(*lines: str) -> PictureText:
    return PictureText(tuple(textnet.TextRead(t, (20, 100 + 30 * i, 160, 124 + 30 * i), 0.95,
                                              -1.0, 1.0, 0.9) for i, t in enumerate(lines)))


def _image() -> Image.Image:
    return Image.new("RGB", (320, 256), (30, 60, 90))


def _id(call: str, trusted: bool = True) -> StationId:
    return StationId("fsk", call, (call,), 1.0, 2.0, 1.1, trusted)


# --- gallery ---------------------------------------------------------------


def test_gallery_labels_a_thumbnail_with_its_call(qtbot) -> None:
    gallery = ImageGalleryWidget()
    qtbot.addWidget(gallery)
    first = gallery.add_image(_image(), Mode.MARTIN_M1)
    key = gallery.add_image(_image(), Mode.MARTIN_M1)
    assert (first, key, gallery.last_key) == (0, 1, 1)

    gallery.set_text(key, _text("CQ DE W1XYZ"), "W1XYZ")
    item = gallery.model().item(0)
    assert item.text() == "martin_m1\nW1XYZ"
    assert item.toolTip() == "Text: CQ DE W1XYZ"

    gallery.set_station_call(key, "K3ABC")  # a trusted ID wins over the text
    assert item.text() == "martin_m1\nK3ABC"
    assert item.toolTip() == "Station ID: K3ABC\nText: CQ DE W1XYZ"
    assert gallery.info(key)[:2] == ("K3ABC", "W1XYZ")
    assert gallery.info(first) == (None, None, None)
    assert gallery.model().item(1).text() == "martin_m1"


def test_gallery_log_qso_carries_the_key(qtbot) -> None:
    gallery = ImageGalleryWidget()
    qtbot.addWidget(gallery)
    key = gallery.add_image(_image(), Mode.ROBOT_36)
    with qtbot.waitSignal(gallery.log_qso_requested, timeout=1000) as got:
        gallery._dispatch_context_action(gallery.model().item(0), "Log QSO…")
    assert got.args[2] == key


# --- RX panel ---------------------------------------------------------------


def _shown(panel: RxPanel) -> np.ndarray:
    img = panel._preview.pixmap().toImage()
    return np.array([[img.pixel(x, y) for x in range(0, img.width(), 7)]
                     for y in range(0, img.height(), 7)])


def test_rx_panel_outlines_text_on_the_preview_only(qtbot) -> None:
    panel = RxPanel()
    qtbot.addWidget(panel)
    panel.resize(400, 400)
    img = _image()
    panel.show_image_complete(img, Mode.MARTIN_M1, 44)
    key = panel.latest_image_key()
    before = _shown(panel)
    assert not panel._read_label.isVisibleTo(panel)

    panel.set_picture_text(key + 1, _text("K3ABC"), "K3ABC")  # another image: no change
    assert (_shown(panel) == before).all()

    panel.set_picture_text(key, _text("K3ABC"), "K3ABC")
    assert (_shown(panel) != before).any()
    assert panel._read_label.isVisibleTo(panel)
    assert "K3ABC" in panel._read_label.text()
    assert panel._current_pil_image is img  # Save keeps the image as received
    assert np.asarray(img).max() == 90

    panel.set_station_call(key, "W1XYZ")
    assert "Station ID: <b>W1XYZ</b>" in panel._read_label.text()


def test_rx_panel_drops_the_outline_while_the_next_image_decodes(qtbot) -> None:
    panel = RxPanel()
    qtbot.addWidget(panel)
    panel.show_image_complete(_image(), Mode.MARTIN_M1, 44)
    panel.set_picture_text(panel.latest_image_key(), _text("K3ABC"), "K3ABC")
    panel.show_image_progress(_image(), Mode.MARTIN_M1, 44, 10, 256)
    assert panel._preview_text is None
    assert not panel._read_label.isVisibleTo(panel)


# --- log form ----------------------------------------------------------------


def _dialog(qtbot) -> LogQsoDialog:
    dlg = LogQsoDialog(QSO(direction="RX", mode="Martin M1",
                           time_utc=datetime(2026, 12, 18, 18, 30, tzinfo=UTC)))
    qtbot.addWidget(dlg)
    return dlg


def test_a_station_id_replaces_a_call_read_from_the_text(qtbot) -> None:
    dlg = _dialog(qtbot)
    assert dlg.suggest_callsign("W1XYZ", source="text")
    assert dlg.suggest_callsign("K3ABC")
    assert dlg._callsign.text() == "K3ABC"
    assert not dlg.suggest_callsign("N0CALL", source="text")
    assert not dlg.suggest_callsign("N0CALL")  # one ID suggestion does not replace another
    assert dlg._callsign.text() == "K3ABC"


def test_nothing_replaces_a_typed_callsign(qtbot) -> None:
    dlg = _dialog(qtbot)
    dlg.suggest_callsign("W1XYZ", source="text")
    dlg._callsign.setText("VE3OA")
    assert not dlg.suggest_callsign("K3ABC")
    assert dlg._callsign.text() == "VE3OA"


# --- main window -------------------------------------------------------------


@pytest.fixture
def window(qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[MainWindow]:
    monkeypatch.setattr("open_sstv.ui.workers.output_stream.play_blocking", MagicMock())
    cfg = AppConfig(first_launch_seen=True, check_for_updates=False, callsign="N0CALL")
    cfg.logbook_db_path = str(tmp_path / "logbook.db")
    cfg.images_save_dir = str(tmp_path / "images")
    monkeypatch.setattr("open_sstv.ui.main_window.load_config", lambda: cfg)
    w = MainWindow(rig=ManualRig())
    qtbot.addWidget(w)
    yield w


def _receive(window: MainWindow, image: Image.Image) -> int:
    """What the live RX path does: the panel adds the image, then the window."""
    window._rx_panel.show_image_complete(image, Mode.MARTIN_M1, 44)
    window._on_rx_image_complete(image, Mode.MARTIN_M1, 44)
    return window._rx_panel.latest_image_key()


def test_text_then_station_id_fill_the_log_form(window: MainWindow) -> None:
    window._config.rx_read_text = False  # drive the reads by hand
    key = _receive(window, _image())
    dlg = window._capture_context[0]  # type: ignore[index]

    window._on_picture_text(key + 5, _text("DE W1XYZ"))  # not this form's image
    assert dlg._callsign.text() == ""
    window._on_picture_text(key, _text("N0CALL DE W1XYZ"))
    assert dlg._callsign.text() == "W1XYZ"
    window._on_rx_station_ids([_id("K3ABC")])
    assert dlg._callsign.text() == "K3ABC"
    assert window._rx_panel.image_info(key)[:2] == ("K3ABC", "W1XYZ")


def test_gallery_logging_uses_what_was_read(window: MainWindow) -> None:
    window._config.rx_read_text = False
    window._config.rx_capture_prompt = "never"
    key = _receive(window, _image())
    window._on_picture_text(key, _text("CQ DE W1XYZ"))
    window._on_gallery_log_qso(_image(), Mode.MARTIN_M1, key)
    assert window._capture_context[0]._callsign.text() == "W1XYZ"  # type: ignore[index]


def test_station_ids_re_read_the_text_with_their_calls(window: MainWindow,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    window._config.rx_capture_prompt = "never"
    asked: list = []
    monkeypatch.setattr(window, "_request_text_read", MagicMock(emit=lambda *a: asked.append(a)))
    key = _receive(window, _image())
    window._on_rx_station_ids([_id("K3ABC", trusted=False)])
    assert [(k, len(ids)) for k, _, ids in asked] == [(key, 0), (key, 1)]
    assert window._rx_panel.image_info(key)[0] is None  # a hint is not shown as the call


def test_reading_text_can_be_turned_off(window: MainWindow,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    window._config.rx_read_text = False
    window._config.rx_capture_prompt = "never"
    _receive(window, _image())
    assert window._text_thread is None


@needs_weights
def test_received_text_reaches_the_gallery(window: MainWindow, qtbot) -> None:
    window._config.rx_capture_prompt = "never"
    img = _image()
    ImageDraw.Draw(img).text((20, 100), "CQ DE K3ABC", font=ImageFont.load_default(size=32),
                             fill=(255, 255, 255))
    key = _receive(window, img)
    qtbot.waitUntil(lambda: window._rx_panel.image_info(key)[1] == "K3ABC", timeout=10_000)
    assert window._rx_panel.image_info(key)[2].summary() == "CQ DE K3ABC"


# --- workers -----------------------------------------------------------------


def test_decode_audio_sends_each_images_station_ids(qapp, monkeypatch: pytest.MonkeyPatch,
                                                    tmp_path: Path) -> None:
    img = DeepImage(_image(), Mode.MARTIN_M1, 44, "vis", 0.0, 0, 256, 0.0, 20.0, 9.0,
                    end_s=115.0, station_ids=(_id("K3ABC"),))
    calls: list = []
    monkeypatch.setattr("open_sstv.ui.offline_workers.load_audio_file",
                        lambda p: (np.ones(8000), 8000))
    monkeypatch.setattr("open_sstv.ui.offline_workers.deep_search",
                        lambda x, fs, steer=False: calls.append(steer) or [img, img])
    worker = OfflineDecodeWorker("x.wav", steer=True)
    order: list = []
    worker.image_complete.connect(lambda *a: order.append("image"))
    worker.station_ids.connect(lambda ids: order.append(ids[0].call))
    worker.run()
    assert calls == [True]
    assert order == ["image", "K3ABC", "image", "K3ABC"]


@needs_weights
def test_text_worker_answers_with_the_key(qapp) -> None:
    worker = TextReadWorker()
    got: list = []
    worker.text_read.connect(lambda k, t: got.append((k, t)))
    worker.read(7, _image(), [])
    assert got and got[0][0] == 7 and isinstance(got[0][1], PictureText)
