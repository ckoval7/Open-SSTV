# SPDX-License-Identifier: GPL-3.0-or-later
"""``ml.text_reading``: the text on a received picture, for the GUI and the CLI."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from open_sstv.core.station_id import StationId
from open_sstv.ml import textnet
from open_sstv.ml.text_reading import PictureText, read_picture_text

needs_weights = pytest.mark.skipif(textnet.load_weights() is None, reason="TextNet weights missing")


def _read(text: str, confidence: float = 0.95, id_match: str | None = None) -> textnet.TextRead:
    return textnet.TextRead(text, (0, 0, 10, 10), confidence, -1.0, 1.0, 0.9, id_match)


def _picture(*lines: str) -> PictureText:
    return PictureText(tuple(_read(t) for t in lines))


def test_only_confident_lines_are_shown() -> None:
    pt = PictureText((_read("K3ABC"), _read("W1XYZ", 0.4), _read("VE3OA", 0.4, "VE3OA")))
    assert [r.text for r in pt.confident] == ["K3ABC", "VE3OA"]
    assert pt.calls == ("K3ABC", "VE3OA")
    assert pt.summary() == "K3ABC · VE3OA"


def test_the_call_after_de_is_the_sender() -> None:
    assert _picture("W1XYZ DE K3ABC", "599").sender_call() == "K3ABC"
    assert _picture("CQ DE K3ABC").sender_call() == "K3ABC"


def test_the_users_own_call_is_not_the_sender() -> None:
    assert _picture("K3ABC", "W1XYZ").sender_call("w1xyz") == "K3ABC"
    assert _picture("W1XYZ DE K3ABC").sender_call("K3ABC") is None


def test_two_calls_and_no_de_is_not_settled() -> None:
    assert _picture("K3ABC", "W1XYZ").sender_call() is None
    assert _picture("599 OHIO").sender_call() is None


@needs_weights
def test_reads_a_picture_and_finds_the_sender() -> None:
    img = Image.new("RGB", (320, 256), (40, 60, 90))
    ImageDraw.Draw(img).text((20, 100), "CQ DE K3ABC", font=ImageFont.load_default(size=32),
                             fill=(255, 255, 255))
    pt = read_picture_text(img)
    assert pt is not None
    assert pt.summary() == "CQ DE K3ABC"
    assert pt.sender_call() == "K3ABC"


@needs_weights
def test_station_id_hints_reach_the_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []
    monkeypatch.setattr("open_sstv.ml.text_reading.read_text",
                        lambda rgb, w, known_calls=(): seen.append(list(known_calls)) or [])
    hint = StationId("cw", "DE K3ABC", ("K3ABC",), 1.0, 2.0, 0.5, trusted=False)
    read_picture_text(np.zeros((256, 320, 3), np.uint8), [hint])
    assert seen == [["K3ABC"]]


def test_no_weights_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("open_sstv.ml.textnet.load_weights", lambda: None)
    assert read_picture_text(np.zeros((8, 8, 3), np.uint8)) is None
