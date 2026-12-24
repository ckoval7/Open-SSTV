# SPDX-License-Identifier: GPL-3.0-or-later
"""``ml.text_reading``: the text on a received picture, for the GUI and the CLI."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from open_sstv.core.station_id import StationId
from open_sstv.ml import textnet
from open_sstv.ml.text_reading import PictureText, read_partial_text, read_picture_text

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
    # K3ABX, not K3ABC: in this font a final C reads as C or O by a hair
    img = Image.new("RGB", (320, 256), (40, 60, 90))
    ImageDraw.Draw(img).text((20, 100), "CQ DE K3ABX", font=ImageFont.load_default(size=32),
                             fill=(255, 255, 255))
    pt = read_picture_text(img)
    assert pt is not None
    assert pt.summary() == "CQ DE K3ABX"
    assert pt.sender_call() == "K3ABX"


@needs_weights
def test_a_picture_coming_in_is_read_only_above_the_last_rows() -> None:
    img = Image.new("RGB", (320, 256), (40, 60, 90))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=32)
    draw.text((20, 40), "CQ DE K3ABX", font=font, fill=(255, 255, 255))
    draw.text((20, 160), "W1XYZ", font=font, fill=(255, 255, 255))
    rgb = np.asarray(img).copy()
    rgb[130:] = 0  # as received so far
    assert read_partial_text(rgb, 130).summary() == "CQ DE K3ABX"
    # the second line half painted: left for the next read
    rgb = np.asarray(img).copy()
    rgb[178:] = 0
    assert read_partial_text(rgb, 178).summary() == "CQ DE K3ABX"
    assert read_partial_text(img, 256).summary() == "CQ DE K3ABX · W1XYZ"
    assert read_partial_text(img, 2).reads == ()


@needs_weights
def test_station_id_hints_reach_the_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []
    monkeypatch.setattr("open_sstv.ml.text_reading.read_text",
                        lambda rgb, w, known_calls=(), audio=None, **calls:
                        seen.append(list(known_calls)) or [])
    hint = StationId("cw", "DE K3ABC", ("K3ABC",), 1.0, 2.0, 0.5, trusted=False)
    read_picture_text(np.zeros((256, 320, 3), np.uint8), [hint])
    assert seen == [["K3ABC"]]


def test_no_weights_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("open_sstv.ml.textnet.load_weights", lambda: None)
    assert read_picture_text(np.zeros((8, 8, 3), np.uint8)) is None


def _doubtful(text: str, chars: tuple[float, ...]) -> textnet.TextRead:
    return textnet.TextRead(text, (0, 0, 10, 10), 0.7, -1.0, 1.0, 0.3, None, chars)


def test_a_doubtful_line_shows_with_its_unsure_characters_marked() -> None:
    sure, unsure = 0.95, 0.4
    line = _doubtful("DE KA0RC", (sure, sure, 1.0, sure, sure, unsure, sure, unsure))
    assert not line.confident and line.shown
    assert line.marked == "DE KA?R?"
    pt = PictureText((line,))
    assert pt.summary() == "DE KA?R?"
    # The sender is only taken from confident text.
    assert pt.sender_call() is None


def test_a_line_mostly_unsure_is_not_shown() -> None:
    line = _doubtful("KN8 X", (0.9, 0.3, 0.3, 1.0, 0.2))
    assert not line.shown
    assert PictureText((line,)).summary() == ""


def test_a_confident_line_is_shown_as_read() -> None:
    line = textnet.TextRead("CQ DE K3ABC", (0, 0, 10, 10), 0.95, -1.0, 1.0, 0.5, None,
                            (1.0,) * 10 + (0.5,))
    assert line.marked == "CQ DE K3ABC"


@needs_weights
def test_character_confidence_is_high_on_clean_text() -> None:
    img = Image.new("RGB", (320, 256), (40, 60, 90))
    ImageDraw.Draw(img).text((20, 100), "73 DE W1XYZ", font=ImageFont.load_default(size=32),
                             fill=(255, 255, 255))
    det, rec = textnet.load_weights()
    rgb = np.asarray(img)
    r = textnet.read_text(rgb, (det, rec))[0]
    assert len(r.chars) == len(r.text)
    assert sum(p >= textnet.SURE_CHAR for p in r.chars) >= len(r.text) - 1


def test_a_decoded_image_is_read_from_its_smoother_copy(monkeypatch) -> None:
    from open_sstv.core.deep_search import DeepImage
    from open_sstv.core.modes import Mode
    from open_sstv.ml import text_reading, textnet

    shown, smooth = np.zeros((8, 8, 3), np.uint8), np.ones((8, 8, 3), np.uint8)
    planes, seen = object(), []
    result = DeepImage(Image.fromarray(shown), Mode.MARTIN_M1, 44, "vis", 0.0, 0, 256, 0.0, 20.0,
                       9.0, audio=planes, text_rgb=smooth)
    text_reading.attach_reading(result)
    monkeypatch.setattr(textnet, "load_weights", lambda: (None, ()))
    monkeypatch.setattr(text_reading, "read_text",
                        lambda rgb, w, audio=None, **kw: seen.append((rgb, audio)) or [])
    text_reading.read_picture_text(result.image, [])
    assert seen[0][0] is smooth and seen[0][1] is planes
