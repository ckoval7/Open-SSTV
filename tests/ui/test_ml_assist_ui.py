# SPDX-License-Identifier: GPL-3.0-or-later
"""ML assist in the GUI: text read on received images, station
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
    return PictureText(tuple(textnet.TextRead(t, (20, 100 + 30 * i, 160, 124 + 30 * i), 0.95)
                             for i, t in enumerate(lines)))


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
    assert 'Station ID: <b><a href="call:W1XYZ">W1XYZ</a></b>' in panel._read_label.text()


def _panel_with_text(qtbot, *lines: str) -> RxPanel:
    panel = RxPanel()
    qtbot.addWidget(panel)
    panel.resize(400, 400)
    panel.show()
    panel.show_image_complete(_image(), Mode.MARTIN_M1, 44)
    panel.set_picture_text(panel.latest_image_key(), _text(*lines), None)
    return panel


def _widget_point(panel: RxPanel, x: float, y: float):  # type: ignore[no-untyped-def]
    """Image pixel (x, y) on the preview label, in its coordinates."""
    from PySide6.QtCore import QPoint  # noqa: PLC0415

    pm = panel._preview.pixmap()
    w = pm.width() / pm.devicePixelRatio()
    h = pm.height() / pm.devicePixelRatio()
    r = panel._preview.contentsRect()
    k = w / 320
    return QPoint(round(r.x() + (r.width() - w) / 2 + x * k),
                  round(r.y() + (r.height() - h) / 2 + y * k))


def test_clicking_a_call_on_the_preview_offers_it_for_tocall(qtbot) -> None:
    from PySide6.QtCore import Qt  # noqa: PLC0415

    panel = _panel_with_text(qtbot, "CQ DE K3ABC")  # box x 20..160, y 100..124
    got: list[str] = []
    panel.call_clicked.connect(got.append)
    qtbot.mouseClick(panel._preview, Qt.MouseButton.LeftButton, pos=_widget_point(panel, 120, 112))
    assert got == ["K3ABC"]
    qtbot.mouseClick(panel._preview, Qt.MouseButton.LeftButton, pos=_widget_point(panel, 250, 30))
    assert got == ["K3ABC"]  # no text there


def test_clicking_a_call_under_the_preview_offers_it_for_tocall(qtbot) -> None:
    panel = _panel_with_text(qtbot, "K3ABC DE W1XYZ", "599 OHIO")
    text = panel._read_label.text()
    assert '<a href="call:K3ABC">K3ABC</a>' in text and '<a href="call:W1XYZ">W1XYZ</a>' in text
    assert "OHIO</a>" not in text
    got: list[str] = []
    panel.call_clicked.connect(got.append)
    panel._read_label.linkActivated.emit("call:W1XYZ")
    assert got == ["W1XYZ"]


def test_the_call_nearest_the_click_is_taken() -> None:
    from open_sstv.ui.rx_panel import _call_in  # noqa: PLC0415

    assert _call_in("K3ABC DE W1XYZ", 0.1) == "K3ABC"
    assert _call_in("K3ABC DE W1XYZ", 0.9) == "W1XYZ"
    assert _call_in("599 OHIO", 0.5) is None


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
    assert [(k, len(ids)) for k, _, ids, _ in asked] == [(key, 0), (key, 1)]
    assert window._rx_panel.image_info(key)[0] is None  # a hint is not shown as the call


def test_pictures_are_read_with_the_calls_they_may_well_show(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """The user's own call, the stations heard lately and the log help the reader."""
    window._config.rx_capture_prompt = "never"
    store = window._logbook_coordinator.store
    store.insert(QSO(direction="RX", callsign="ve2jcw", mode="Martin M1"))
    window._on_rx_station_ids([_id("K3ABC")])  # trusted: heard
    window._on_rx_station_ids([_id("W9HINT", trusted=False)])  # a hint is not heard
    window._on_picture_text(0, _text("CQ DE W7ONCE", "W7ONCE"))  # one picture: may be a misread
    window._on_picture_text(0, _text("CQ DE W1XYZ"))
    window._on_picture_text(1, _text("W1XYZ"))  # read twice: heard
    asked: list = []
    monkeypatch.setattr(window, "_request_text_read", MagicMock(emit=lambda *a: asked.append(a)))
    _receive(window, _image())
    likely, recent = asked[-1][3]
    assert recent[0] == "N0CALL"
    assert recent.index("W1XYZ") < recent.index("K3ABC")  # newest first
    assert likely == ["VE2JCW"] and "W9HINT" not in recent and "W7ONCE" not in recent


def _progress(window: MainWindow, image: Image.Image, lines: int) -> None:
    """A tick of live receive: ``lines`` of 256 are in."""
    window._rx_panel.show_image_progress(image, Mode.MARTIN_M1, 44, lines, 256)
    window._read_live_picture(image, Mode.MARTIN_M1, 44, lines, 256)


def test_the_picture_being_received_is_read_as_it_comes_in(
        window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window._config.rx_capture_prompt = "never"
    asked: list = []
    monkeypatch.setattr(window, "_request_live_text_read",
                        MagicMock(emit=lambda *a: asked.append(a)))
    monkeypatch.setattr(window, "_request_text_read", MagicMock())
    img = _image()
    _progress(window, img, 8)  # too few rows yet
    _progress(window, img, 32)
    _progress(window, img, 64)  # the first read is not back: wait for it
    assert [a[2] for a in asked] == [32]
    key = asked[0][0]
    window._on_picture_text(key, _text("CQ DE W1XYZ"))
    assert "Text so far" in window._rx_panel._read_label.text()
    _progress(window, img, 64)
    assert [a[2] for a in asked] == [32, 64]

    # the picture ends; its last live read comes back too late to show
    gallery_key = _receive(window, img)
    window._on_picture_text(key, _text("CQ DE K3ABC"))
    assert window._rx_panel.image_info(gallery_key)[2].summary() == "CQ DE W1XYZ"
    assert window._rx_panel.image_info(gallery_key)[1] is None  # the full read names the sender
    assert "Text so far" not in window._rx_panel._read_label.text()
    _progress(window, img, 32)  # the next picture is read anew
    assert asked[-1][2] == 32 and asked[-1][0] != key


def test_reading_text_can_be_turned_off(window: MainWindow,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    window._config.rx_read_text = False
    window._config.rx_capture_prompt = "never"
    _receive(window, _image())
    _progress(window, _image(), 128)
    assert window._text_thread is None


@needs_weights
def test_received_text_reaches_the_gallery(window: MainWindow, qtbot) -> None:
    window._config.rx_capture_prompt = "never"
    img = _image()
    ImageDraw.Draw(img).text((20, 100), "CQ DE K3ABX", font=ImageFont.load_default(size=32),
                             fill=(255, 255, 255))
    key = _receive(window, img)
    qtbot.waitUntil(lambda: window._rx_panel.image_info(key)[1] == "K3ABX", timeout=10_000)
    assert window._rx_panel.image_info(key)[2].summary() == "CQ DE K3ABX"


# --- workers -----------------------------------------------------------------


def test_text_worker_always_answers_a_live_read(qapp, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):
        raise RuntimeError("no")

    monkeypatch.setattr("open_sstv.ml.text_reading.read_partial_text", boom)
    worker = TextReadWorker()
    got: list = []
    worker.text_read.connect(lambda k, t: got.append((k, t)))
    worker.read_partial(-3, _image(), 100)
    assert got == [(-3, None)]


def test_decode_audio_sends_each_images_station_ids(qapp, monkeypatch: pytest.MonkeyPatch,
                                                    tmp_path: Path) -> None:
    img = DeepImage(_image(), Mode.MARTIN_M1, 44, "vis", 0.0, 0, 256, 0.0, 20.0, 9.0,
                    end_s=115.0, station_ids=(_id("K3ABC"),))
    calls: list = []
    monkeypatch.setattr("open_sstv.ui.offline_workers.load_audio_file",
                        lambda p: (np.ones(8000), 8000))
    monkeypatch.setattr("open_sstv.ui.offline_workers.deep_search",
                        lambda x, fs, steer=False, **options:
                        calls.append(steer) or [img, img])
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


def test_a_clicked_call_becomes_tocall(window: MainWindow) -> None:
    window._rx_panel.call_clicked.emit("W1XYZ")
    assert window._tx_panel.get_qso_state().tocall == "W1XYZ"


def test_a_call_with_unsure_characters_goes_to_tocall_marked(window: MainWindow) -> None:
    window._rx_panel.call_clicked.emit("KA?RG")
    assert window._tx_panel.get_qso_state().tocall == "KA?RG"
    assert "Replace each ?" in window.statusBar().currentMessage()
    assert "f0b43c" in window._tx_panel._qso_widget._tocall.styleSheet()
    window._tx_panel._qso_widget._tocall.setText("KA0RG")
    assert window._tx_panel._qso_widget._tocall.styleSheet() == ""


def test_an_unsure_call_in_the_read_line_is_a_link(qtbot) -> None:
    panel = RxPanel()
    qtbot.addWidget(panel)
    sure, unsure = 0.95, 0.4
    read = textnet.TextRead("DE KA0RC", (20, 100, 160, 124), 0.7, None,
                            (sure, sure, 1.0, sure, sure, unsure, sure, unsure))
    key = panel._gallery.add_image(_image(), Mode.MARTIN_M2)
    panel.set_picture_text(key, PictureText((read,)), None)
    panel._set_preview_key(key)
    assert 'href="call:KA?R?"' in panel._read_label.text()
    assert panel.call_at(130, 110) == "KA?R?"


def test_a_call_in_stacked_letters_is_picked_by_height(qtbot) -> None:
    panel = RxPanel()
    qtbot.addWidget(panel)
    column = textnet.TextRead("W1XYZ K3ABX", (290, 10, 314, 250), 1.0)
    key = panel._gallery.add_image(_image(), Mode.MARTIN_M2)
    panel.set_picture_text(key, PictureText((column,)), None)
    panel._set_preview_key(key)
    assert panel.call_at(310, 30) == "W1XYZ"
    assert panel.call_at(292, 220) == "K3ABX"


def test_live_images_carry_their_recording_to_the_reader(window: MainWindow,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from open_sstv.ml.text_reading import (
        AUDIO_INFO_KEY,
        RECORDING_INFO_KEY,
        RESTORED_INFO_KEY,
    )

    monkeypatch.setattr(window, "_request_picture_text", lambda *a: None)
    first, second = _image(), _image()
    rec = np.zeros(4800)
    window._on_rx_audio_ready(rec, Mode.MARTIN_M1, 44, 48_000)
    _receive(window, first)
    assert first.info[RECORDING_INFO_KEY] == (rec, 48_000, Mode.MARTIN_M1)
    first.info[RESTORED_INFO_KEY] = "copy"  # as the reader leaves it
    first.info.pop(RECORDING_INFO_KEY)
    _receive(window, second)  # no recording this time (offline decode, say)
    assert RESTORED_INFO_KEY not in first.info  # only the newest image keeps its copy
    assert AUDIO_INFO_KEY not in first.info
    assert RECORDING_INFO_KEY not in second.info


def test_a_label_moves_aside_for_the_one_already_there() -> None:
    """The top line's label has no room above, so it used to go below, under
    the next line's label."""
    from PySide6.QtCore import QRect, QSize  # noqa: PLC0415

    from open_sstv.ui.rx_panel import _place_tags  # noqa: PLC0415

    top, below = QRect(2, 6, 110, 28), QRect(10, 52, 170, 60)
    a, b = _place_tags([top, below], [QSize(44, 16)] * 2, QSize(320, 256))

    assert a is not None and b is not None
    assert not a.intersects(b)
    for tag in (a, b):
        assert QRect(0, 0, 320, 256).contains(tag)
        assert not tag.intersects(top) and not tag.intersects(below)


def test_labels_never_overlap_however_crowded() -> None:
    import random  # noqa: PLC0415
    from itertools import combinations  # noqa: PLC0415

    from PySide6.QtCore import QRect, QSize  # noqa: PLC0415

    from open_sstv.ui.rx_panel import _place_tags  # noqa: PLC0415

    rng = random.Random(1)
    for _ in range(200):
        n = rng.randint(1, 14)
        boxes = [
            QRect(rng.randint(0, 280), rng.randint(0, 230), rng.randint(8, 200), rng.randint(8, 60))
            for _ in range(n)
        ]
        sizes = [QSize(rng.randint(20, 160), 16) for _ in range(n)]
        tags = [t for t in _place_tags(boxes, sizes, QSize(320, 256)) if t is not None]
        assert tags
        assert not any(a.intersects(b) for a, b in combinations(tags, 2))
        assert all(QRect(0, 0, 320, 256).contains(t) for t in tags)


def test_gallery_makes_room_for_a_callsign_read_after_the_image(qtbot) -> None:
    from PySide6.QtWidgets import QApplication

    gallery = ImageGalleryWidget()
    qtbot.addWidget(gallery)
    gallery.resize(560, 190)
    gallery.show()

    def fits(row: int) -> bool:
        QApplication.processEvents()
        ix = gallery._model.index(row, 0)
        return gallery.visualRect(ix).height() >= gallery.sizeHintForIndex(ix).height()

    first = gallery.add_image(Image.new("RGB", (320, 256)), Mode.MARTIN_M2)
    assert fits(0)
    gallery.set_text(first, None, "K3ABC")
    assert fits(0)
    second = gallery.add_image(Image.new("RGB", (320, 256)), Mode.ROBOT_36)
    assert fits(0) and fits(1)
    gallery.set_station_call(second, "W1XYZ")
    assert fits(0) and fits(1)
