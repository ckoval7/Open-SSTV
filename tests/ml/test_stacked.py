"""Stacked letters: a word written one letter under another."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from open_sstv.ml import stacked, textnet
from open_sstv.ml.text_reading import read_partial_text

needs_weights = pytest.mark.skipif(textnet.load_weights() is None or stacked.load_stack() is None,
                                   reason="TextNet or stacked-letter weights missing")


def _letter(x: int, y: int, w: int = 20, h: int = 26) -> tuple[tuple[int, int, int, int], float]:
    return (x, y, x + w, y + h), 0.9


def test_letters_one_under_another_make_a_column() -> None:
    left = [_letter(10, 20 + 34 * i) for i in range(5)]
    right = [_letter(280, 40 + 34 * i) for i in range(3)]
    cols = stacked.columns(left[::-1] + right)
    assert sorted(len(c) for c in cols) == [3, 5]
    five = next(c for c in cols if len(c) == 5)
    assert [b[1] for b, _ in five] == [20 + 34 * i for i in range(5)]


def test_a_letter_far_below_or_much_larger_starts_a_new_column() -> None:
    col = [_letter(10, 20), _letter(10, 54), _letter(10, 200), _letter(10, 234, h=60)]
    assert [len(c) for c in stacked.columns(col, min_letters=1)] == [2, 1, 1]
    assert stacked.columns([_letter(10, 20)]) == []  # a lone letter is no column


def test_a_column_gets_back_the_word_space_it_cannot_show() -> None:
    assert stacked._spaced("CQSSTV") == "CQ SSTV"
    assert stacked._spaced("DEK3ABX") == "DE K3ABX"
    assert stacked._spaced("K3ABX") == "K3ABX"


def test_the_second_reader_agrees_despite_a_doubled_letter_read_once() -> None:
    assert stacked._agree("KG5JJ", "KG5JJ")
    assert stacked._agree("KG5JJ", "KG5J")
    assert not stacked._agree("KG5JJ", "KG5")
    assert not stacked._agree("KG5JJ", "KE5JJ")


def test_letters_the_readers_disagree_on_are_marked_unsure() -> None:
    chars = (0.95,) * 7
    got = stacked._doubted("CQ SSTV", chars, "CQSSTY")
    assert [p < textnet.SURE_CHAR for p in got] == [False] * 6 + [True]
    assert stacked._doubted("CQ SSTV", chars, "QSSTV") == chars  # another length: left alone


def test_a_line_read_inside_a_column_gives_way_to_it() -> None:
    col = textnet.TextRead("KG5JJ", (290, 40, 314, 227), 1.0, 0.0, 1.0, 1.0)
    inside = textnet.TextRead("55", (288, 100, 316, 130), 0.4, -2.0, 0.0, 0.2)
    beside = textnet.TextRead("CQ SSTV", (20, 100, 200, 130), 0.95, -0.3, 1.0, 0.9)
    assert textnet.with_stacked([inside, beside], [col]) == [beside, col]


def test_without_the_models_no_columns_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stacked, "load_stack", lambda: None)
    assert stacked.read_stacked(np.zeros((256, 320, 3), np.uint8)) == []


def _card() -> Image.Image:
    img = Image.new("RGB", (320, 256), (40, 60, 90))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=30)
    for i, c in enumerate("K3ABX"):
        draw.text((280, 10 + 36 * i), c, font=font, fill=(255, 255, 220))
    draw.text((20, 100), "CQ SSTV", font=ImageFont.load_default(size=32), fill=(255, 255, 255))
    return img


@needs_weights
def test_stacked_letters_are_read_with_the_lines() -> None:
    reads = textnet.read_text(np.asarray(_card()))
    assert [(r.text, r.confident) for r in reads] == [("K3ABX", True), ("CQ SSTV", True)]
    # A lone letter of the column may be found, but is never shown.
    lines = textnet.read_text(np.asarray(_card()), stacked=False)
    assert [r.text for r in lines if r.shown] == ["CQ SSTV"]


@needs_weights
def test_a_column_coming_in_is_shown_only_once_it_has_ended() -> None:
    img = _card()
    for rows in (150, 200):  # letters still to come below
        rgb = np.asarray(img).copy()
        rgb[rows:] = 0
        assert read_partial_text(rgb, rows).summary() == "CQ SSTV"
    rgb = np.asarray(img).copy()
    rgb[250:] = 0
    assert read_partial_text(rgb, 250).summary() == "K3ABX · CQ SSTV"


@needs_weights
def test_a_column_the_second_reader_reads_otherwise_is_not_confident(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stacked, "read_down", lambda rgb, box, down, beam=12: "K3ABY")
    column = next(r for r in textnet.read_text(np.asarray(_card())) if r.text == "K3ABX")
    assert not column.confident
    assert column.marked == "K3AB?"
