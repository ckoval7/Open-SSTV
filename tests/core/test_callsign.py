# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``open_sstv.core.callsign``: what stations write on pictures."""
from __future__ import annotations

import pytest

from open_sstv.core.callsign import classify, is_callsign, normalize, repairs, score

# Calls read off on-air decodes, plus common shapes from around the world.
CALLS = ["K1FRA", "KS4YX", "VE2JCW", "KDØYTE", "K9NYO", "K1LNF", "VA3RTG", "AEØBE", "KAØRG",
         "W1AW", "G4ABC", "2E0XYZ", "HB9ABC", "JA1XYZ", "VK2ABC", "9A1A", "4X4AB", "KP4AA",
         "KL7BP", "N9XYZ/P", "DL1ABC/P", "YO2VJI"]
NOT_CALLS = ["OREO", "SSTV", "595", "73", "CQ", "FN42", "FN42AB", "1616", "Q1ABC", "0K1A",
             "KIFRA", "2026", "MERRY", "KL73BP"]


@pytest.mark.parametrize("call", CALLS)
def test_real_callsigns_parse(call: str) -> None:
    assert is_callsign(call)


@pytest.mark.parametrize("text", NOT_CALLS)
def test_other_tokens_are_not_callsigns(text: str) -> None:
    assert not is_callsign(text)


def test_slashed_zero_normalizes() -> None:
    assert normalize("de kaØrg  ron") == "DE KA0RG RON"


@pytest.mark.parametrize(("text", "kind"), [
    ("CQ", "keyword"), ("K1FRA", "call"), ("FN42ab", "grid"), ("595", "report"),
    ("5x9", "report"), ("12/17/2026", "date"), ("1616Z", "time"), ("MERRY", "word"),
    ("#?7", "junk"),
])
def test_classify(text: str, kind: str) -> None:
    assert classify(text).kind == kind


def test_repairs_fix_confusable_characters() -> None:
    assert "K1FRA" in repairs("KIFRA")
    assert "K9NYO" in repairs("K9NY0") or "K9NY0" in repairs("K9NY0")


def test_score_prefers_ham_text_over_noise() -> None:
    assert score("CQ DE K1FRA") > score("MERRY CHRISTMAS") > score("#7! %%")


def test_a_call_with_unsure_characters_still_counts() -> None:
    from open_sstv.core.callsign import has_unsure, is_partial_callsign

    assert is_partial_callsign("KS?OT") is False  # no sure digit: any word fits
    assert is_partial_callsign("K?4ABC")
    assert is_partial_callsign("KA?R?", anchored=True)
    assert not is_partial_callsign("KA?R?")
    assert not is_partial_callsign("????A", anchored=True)  # more than half unsure
    assert not is_partial_callsign("K3ABC")  # nothing marked: not partial
    assert has_unsure("KA?RG") and not has_unsure("KA0RG")


def test_call_words_take_marked_calls_where_a_call_goes() -> None:
    from open_sstv.core.callsign import call_words

    assert call_words("DE KA?R?") == [(3, "KA?R?")]
    assert call_words("W1AW DE K?ABC") == [(0, "W1AW"), (8, "K?ABC")]
    assert call_words("? KS4OT J?MMY") == [(2, "KS4OT")]
    assert call_words("OP: ??N") == []
