"""TextNet's NumPy side: crops, heatmap boxes, CTC decoding and the grammar rerank."""
from __future__ import annotations

import math

import numpy as np
import pytest

from open_sstv.ml import textnet as tn


def _logp(path: str, n_per: int = 3, p: float = 0.9) -> np.ndarray:
    """Columns that spell ``path`` (``_`` is blank), each held ``n_per`` columns."""
    rows = []
    for c in path:
        k = 0 if c == "_" else tn.CHARSET.index(c) + 1
        row = np.full(tn.N_CLASSES, (1 - p) / (tn.N_CLASSES - 1))
        row[k] = p
        rows += [row] * n_per
    return np.log(np.array(rows))


def test_labels_fold_case_and_drop_unknown_characters():
    assert tn.encode_label("Op: Bob") == tn.encode_label("OP: BOB")
    assert tn.label_ok("CQ de K1ABC/P 73 1.13 Ø")
    assert not tn.label_ok("Hello!")
    assert len(tn.encode_label("A!B")) == 2


def test_crop_line_shape():
    rgb = np.zeros((100, 200, 3), np.uint8)
    x = tn.crop_line(rgb, (10, 40, 110, 60))
    assert x.shape[:2] == (4, tn.CROP_H)
    assert x.shape[2] % tn.REC_STRIDE == 0
    # 100 × 20 box, padded by 5 on each side: 110 × 30 scaled to 32 rows.
    assert abs(x.shape[2] - 110 * tn.CROP_H / 30) <= tn.REC_STRIDE
    assert np.allclose(x, -0.5)


def test_boxes_from_map():
    prob = np.zeros((20, 30), np.float32)
    prob[2:4, 3:10] = 0.9
    prob[10:12, 5:6] = 0.9  # two cells: below min_cells
    boxes = tn.boxes_from_map(prob, (80, 120))
    assert len(boxes) == 1
    (box, score), = boxes
    assert box == (12, 8, 40, 16)
    assert score == pytest.approx(0.9)


def test_greedy_merges_repeats_and_drops_blanks():
    assert tn.greedy(_logp("K_11_A")) == "K1A"
    assert tn.greedy(_logp("CC_Q")) == "CQ"


def test_beam_search_finds_the_greedy_reading_when_it_is_clear():
    cands = tn.beam_search(_logp("_K_1_A_B_C_"))
    assert cands[0][0] == "K1ABC"
    assert cands[0][1] > cands[-1][1]


def test_beam_search_sums_alignments():
    # Two columns: best path is blank-blank (p .36), but "A" has two paths
    # (A-blank, blank-A, A-A) adding to .64.
    lp = np.full((2, tn.N_CLASSES), math.log(1e-6))
    lp[:, 0] = math.log(0.6)
    lp[:, tn.CHARSET.index("A") + 1] = math.log(0.4)
    assert tn.greedy(lp) == ""
    best, score = tn.beam_search(lp)[0]
    assert best == "A"
    assert score == pytest.approx(math.log(0.64), abs=1e-3)


def test_rerank_prefers_a_callsign_when_the_picture_is_ambiguous():
    cands = [("KIFRA", -1.0), ("K1FRA", -1.4)]
    assert tn.rerank(cands)[0] == "K1FRA"
    # A clear reading is kept even if it parses worse.
    assert tn.rerank([("KIFRA", -0.1), ("K1FRA", -6.0)])[0] == "KIFRA"


def test_no_weights_reads_nothing(monkeypatch):
    monkeypatch.setattr(tn, "load_weights", lambda: None)
    monkeypatch.setattr(tn, "_load", lambda name: None)
    rgb = np.zeros((64, 64, 3), np.uint8)
    assert tn.read_text(rgb) == []
    assert tn.read_line(rgb, (0, 0, 32, 16)) is None
    assert tn.legibility([]) == 0.0


def test_weakest_is_the_most_doubtful_character():
    lp = _logp("K_1_A")
    lp[7] = np.log(np.full(tn.N_CLASSES, 0.4 / (tn.N_CLASSES - 1)))  # one "1" column drops to 0.6
    lp[7, tn.CHARSET.index("1") + 1] = np.log(0.6)
    assert tn.weakest(lp) == pytest.approx(0.6, abs=1e-6)
    assert tn.weakest(_logp("___")) == 0.0


def test_ctc_log_likelihood_sums_every_alignment():
    lp = np.full((2, tn.N_CLASSES), math.log(1e-6))
    lp[:, 0] = math.log(0.6)
    lp[:, tn.CHARSET.index("A") + 1] = math.log(0.4)
    # "A": A-blank, blank-A, A-A = .24 + .24 + .16; "" : blank-blank = .36
    assert tn.ctc_log_likelihood(lp, "A") == pytest.approx(math.log(0.64), abs=1e-4)
    assert tn.ctc_log_likelihood(lp, "") == pytest.approx(math.log(0.36), abs=1e-4)
    # "AA" needs a blank between the two As: impossible in two columns.
    assert tn.ctc_log_likelihood(lp, "AA") < -20
    assert tn.ctc_log_likelihood(_logp("_K_1_"), "K1") > tn.ctc_log_likelihood(_logp("_K_1_"), "KI")


def test_merge_boxes_joins_words_but_not_separate_items():
    words = [((10, 10, 40, 30), 0.8), ((48, 11, 90, 30), 0.6)]  # gap 8, height 20
    (box, _), = tn.merge_boxes(words)
    assert box == (10, 10, 90, 30)
    apart = [((10, 10, 40, 30), 0.8), ((100, 10, 140, 30), 0.8)]  # gap 60: two items
    assert len(tn.merge_boxes(apart)) == 2
    stacked = [((10, 10, 40, 30), 0.8), ((10, 34, 40, 54), 0.8)]  # lines above each other
    assert len(tn.merge_boxes(stacked)) == 2


_SHIPPED = tn.load_weights()
needs_weights = pytest.mark.skipif(_SHIPPED is None, reason="TextNet weights not installed")


@needs_weights
def test_shipped_weights_use_this_charset():
    det, recs = _SHIPPED
    assert len(recs) == len(tn.REC_FILES)
    for rec in recs:
        assert rec.meta["charset"] == tn.CHARSET
        assert rec["out.weight"].shape[0] == tn.N_CLASSES


@needs_weights
@pytest.mark.parametrize(
    ("text", "size"), [("CQ DE W1AW", 24), ("K3ABC 599 OHIO", 20), ("VE3XYZ FN03", 28)]
)
def test_shipped_weights_read_a_rendered_line(text, size):
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (320, 256), (40, 60, 90))
    ImageDraw.Draw(img).text((20, 100), text, font=ImageFont.load_default(size=size),
                             fill=(255, 255, 255))
    rgb = np.asarray(img).astype(np.float64)
    rgb = np.clip(rgb + np.random.default_rng(0).normal(0, 6, rgb.shape), 0, 255).astype(np.uint8)
    reads = tn.read_text(rgb)
    assert [r.text for r in reads] == [text]
    x0, y0, x1, y1 = reads[0].box
    assert x0 <= 24
    assert y0 <= 130
    assert y1 >= 100
    assert reads[0].confidence > 0.8


@needs_weights
def test_shipped_weights_read_nothing_in_noise():
    rgb = np.random.default_rng(1).integers(0, 256, (256, 320, 3), dtype=np.uint8)
    assert not [r for r in tn.read_text(rgb) if r.confident]


def test_station_id_confirms_a_reading_that_matches():
    lp = _logp("K_3_A_B_C")
    text, _, match = tn.apply_ids(lp, "K3ABC", tn.ctc_log_likelihood(lp, "K3ABC"), ["k3abc"])
    assert (text, match) == ("K3ABC", "K3ABC")


def test_station_id_corrects_a_doubtful_character():
    # The second character is torn between 3 (0.5) and 8 (0.4): the ID says 8.
    rows = []
    for c, alt in zip("K38ABC", [None, "8", None, None, None, None], strict=True):
        k = tn.CHARSET.index(c) + 1
        row = np.full(tn.N_CLASSES, 0.01)
        row[k] = 0.5 if alt else 0.9
        if alt:
            row[tn.CHARSET.index(alt) + 1] = 0.4
        rows += [row / row.sum()] * 2 + [np.eye(tn.N_CLASSES)[0] * 0.9 + 0.1 / tn.N_CLASSES]
    lp = np.log(np.array(rows))
    lp = lp[[i for i in range(len(rows)) if i % 3 != 2 or i // 3 != 1]]  # K3 / 8ABC
    text, lp_read, _ = tn.rerank(tn.beam_search(lp))
    assert text.startswith("K3")
    fixed, _, match = tn.apply_ids(lp, text, lp_read, ["K8ABC"])
    assert (fixed, match) == ("K8ABC", "K8ABC")


def test_station_id_cannot_write_what_the_picture_does_not_show():
    lp = _logp("K_3_A_B_C")
    text, lp_read, _ = tn.rerank(tn.beam_search(lp))
    # Two edits away but unsupported by the columns: refused.
    assert tn.apply_ids(lp, text, lp_read, ["W3AXC"]) == (text, lp_read, None)
    # A different call altogether is not considered.
    assert tn.apply_ids(lp, text, lp_read, ["VE7QRP"])[2] is None


def test_a_confirmed_reading_counts_as_confident():
    r = tn.TextRead("K3ABC", (0, 0, 1, 1), 0.5, -3.0, 2.0, 0.4, id_match="K3ABC")
    assert r.confident
    assert not tn.TextRead("K3ABC", (0, 0, 1, 1), 0.5, -3.0, 2.0, 0.4).confident


def test_a_short_reading_is_not_confident_without_an_id():
    """Two or three characters at high confidence are mostly marks read as text."""
    assert not tn.TextRead("73", (0, 0, 8, 8), 0.95, -0.1, 1.0, 0.9).confident
    assert tn.TextRead("73", (0, 0, 8, 8), 0.95, -0.1, 1.0, 0.9, "73").confident
    assert tn.TextRead("W1AW", (0, 0, 8, 8), 0.95, -0.1, 1.0, 0.9).confident


def test_align_places_each_character():
    logp = _logp("_K__3_A_B_C_")
    spans = tn.align(logp, "K3ABC")
    assert spans == [(3, 5), (12, 14), (18, 20), (24, 26), (30, 32)]
    assert tn.align(logp, "") == []


def _mixed(parts: list[tuple[str, float]]) -> np.ndarray:
    return np.concatenate([_logp(path, p=p) for path, p in parts])


def test_an_id_vouches_for_its_call_not_for_the_rest_of_a_doubtful_line(monkeypatch):
    """A house beside the call read as a doubtful "CQ": keep the call alone."""
    line = _mixed([("_C_Q_", 0.35), (" _K_B_3_R_C_O_", 0.97)])
    call = _mixed([("_K_B_3_R_C_O_", 0.97)])
    crops = iter([line, call])
    monkeypatch.setattr(tn, "read_logits", lambda rec, crop: next(crops))
    rgb = np.zeros((64, 320, 3), np.uint8)
    r = tn.read_line(rgb, (40, 20, 280, 44), rec=("stub",), known_calls=["KB3RCO"])
    assert r is not None
    assert r.text == "KB3RCO" and r.id_match == "KB3RCO" and r.confident
    x0, _, x1, _ = r.box
    assert x0 > 40 and x1 <= 280
    assert x0 > 40 + 0.25 * 240  # the "CQ" columns are left out


def test_an_id_keeps_a_confident_line_whole(monkeypatch):
    line = _mixed([("_C_Q_ _D_E_ _K_B_3_R_C_O_", 0.999)])
    monkeypatch.setattr(tn, "read_logits", lambda rec, crop: line)
    r = tn.read_line(np.zeros((64, 320, 3), np.uint8), (40, 20, 280, 44), rec=("stub",),
                     known_calls=["KB3RCO"])
    assert r is not None and r.text == "CQ DE KB3RCO" and r.id_match == "KB3RCO"


def test_big_text_is_found_at_half_scale(monkeypatch) -> None:
    """A big line the full-scale map misses comes from the half-scale pass;
    one that overlaps a full-scale box, or is short, does not."""
    import numpy as np

    from open_sstv.ml import textnet as tn

    calls: list = []

    def fake_map(det, rgb, audio=None):
        calls.append(rgb.shape)
        h, w = rgb.shape[0] // tn.DET_STRIDE, rgb.shape[1] // tn.DET_STRIDE
        p = np.zeros((h, w), np.float32)
        if rgb.shape[0] == 256:      # full scale: only the small line at the bottom
            p[55:58, 40:70] = 0.9
        else:                        # half scale: big line at the top, and the bottom again
            p[1:9, 0:35] = 0.9
            p[27:29, 20:35] = 0.9
        return p
    monkeypatch.setattr(tn, "detect_map", fake_map)
    monkeypatch.setattr(tn, "_load", lambda name: None)  # the finder's own boxes
    boxes = tn.detect_boxes(None, np.zeros((256, 320, 3), np.uint8))
    assert calls == [(256, 320, 3), (128, 160, 3)]
    assert (160, 220, 280, 232) in boxes
    assert (0, 8, 280, 72) in boxes
    assert len(boxes) == 2


def _edge_maps(boxes: list[tuple[int, int, int, int]], shape: tuple[int, int]) -> np.ndarray:
    """What a perfect edge model says on ``shape`` cells about the nearest of ``boxes``."""
    cy, cx = (np.arange(shape[0]) + 0.5) * 4, (np.arange(shape[1]) + 0.5) * 4
    out = np.zeros((4, *shape), np.float32)
    for i, y in enumerate(cy):
        x0, y0, x1, y1 = min(boxes, key=lambda b: abs((b[1] + b[3]) / 2 - y))
        for j, x in enumerate(cx):
            d = np.minimum((x - x0, y - y0, x1 - x, y1 - y), tn.EDGE_REACH)
            out[:, i, j] = d / tn.EDGE_UNIT
    return out


def test_touching_lines_come_apart_at_their_own_edges() -> None:
    lines = [(10, 9, 110, 30), (10, 34, 70, 55)]
    prob = np.zeros((20, 40))
    prob[2:14, 2:28] = 0.9  # one region over both lines
    prob[8:14, 18:] = 0.0
    assert len(tn.boxes_from_map(prob, (80, 160))) == 1
    got = sorted((b for b, _ in tn.lines_from_maps(prob, _edge_maps(lines, prob.shape), (80, 160))),
                 key=lambda b: b[1])
    assert got == lines


def test_a_box_drops_the_shadow_the_finder_took_in() -> None:
    letters = (10, 20, 90, 40)
    prob = np.zeros((20, 40))
    prob[2:10, 2:24] = 0.9  # from row 8: the shadow above the letters
    edges = _edge_maps([letters], prob.shape)
    assert tn.refine_box((8, 8, 96, 40), prob, edges, (80, 160)) == letters


def test_a_box_the_edges_would_collapse_is_kept() -> None:
    prob = np.full((10, 20), 0.9)
    assert tn.refine_box((0, 0, 80, 40), prob, np.zeros((4, 10, 20)), (40, 80)) == (0, 0, 80, 40)


def test_every_model_stays_loaded() -> None:
    assert tn._load.cache_info().maxsize is None  # one read uses them all


def test_box_edges_can_sit_between_cell_centres() -> None:
    from open_sstv.ml import textnet as tn

    p = np.zeros((10, 10), np.float32)
    p[3:6, 2:8] = 0.9
    p[2, 2:8], p[6, 2:8] = 0.3, 0.6
    assert tn.boxes_from_map(p, (40, 40))[0][0] == (8, 12, 32, 28)  # outer cell sides
    assert tn.boxes_from_map(p, (40, 40), edge=0.5)[0][0] == (8, 11, 32, 27)
    assert tn.boxes_from_map(p, (40, 40), edge=0.7)[0][0] == (8, 12, 32, 25)


def _torn(word: str, pos: int, alt: str, p: float, q: float) -> np.ndarray:
    """``word`` with character ``pos`` read at ``p`` and ``alt`` at ``q`` there."""
    rows = []
    for i, c in enumerate(word):
        row = np.full(tn.N_CLASSES, 0.005)
        row[tn.CHARSET.index(c) + 1] = p if i == pos else 0.95
        if i == pos:
            row[tn.CHARSET.index(alt) + 1] = q
        rows += [row / row.sum()] * 2 + [np.eye(tn.N_CLASSES)[0] * 0.95 + 0.05 / tn.N_CLASSES]
    return np.log(np.array(rows))


def test_a_likely_call_fixes_only_a_character_the_reader_doubted():
    lp = _torn("K3ABC", 1, "8", 0.5, 0.4)
    text, lp_read, _ = tn.rerank(tn.beam_search(lp))
    chars = tn.char_confidence(lp, text)
    assert text == "K3ABC" and chars[1] < tn.SURE_CHAR
    assert tn.apply_priors(lp, text, lp_read, chars, [], ["K8ABC"])[::2] == ("K8ABC", "K8ABC")
    # Only a recent call fixes: a logged one must match as read.
    assert tn.apply_priors(lp, text, lp_read, chars, ["K8ABC"])[2] is None
    # A sure character is never changed, however close the call.
    assert tn.apply_priors(lp, text, lp_read, chars, [], ["K3ABD"])[2] is None
    # Nor are two characters, nor a call of another length.
    assert tn.apply_priors(lp, text, lp_read, chars, [], ["K8ABD", "K8AB"])[2] is None
    # A reading equal to a likely call matches as it is.
    assert tn.apply_priors(lp, text, lp_read, chars, ["k3abc"])[::2] == ("K3ABC", "K3ABC")


def test_a_likely_call_needs_the_picture_to_back_it():
    lp = _torn("K3ABC", 1, "8", 0.85, 0.03)  # 3 is unsure, but 8 has no support
    text, lp_read, _ = tn.rerank(tn.beam_search(lp))
    chars = tn.char_confidence(lp, text)
    assert tn.apply_priors(lp, text, lp_read, chars, [], ["K8ABC"])[2] is None


def test_a_likely_call_vouches_only_for_a_line_that_reads_well_enough(monkeypatch):
    rgb = np.zeros((64, 320, 3), np.uint8)
    good = _mixed([("_K_3_A_B_C_", 0.95)])  # line confidence 0.72
    monkeypatch.setattr(tn, "read_logits", lambda rec, crop: good)
    r = tn.read_line(rgb, (40, 20, 280, 44), rec=("stub",), likely_calls=["K3ABC"])
    assert r is not None and r.prior_match == "K3ABC" and r.confident and r.id_match is None
    assert not tn.read_line(rgb, (40, 20, 280, 44), rec=("stub",)).confident
    poor = _mixed([("_K_3_A_B_C_", 0.9)])  # 0.50
    monkeypatch.setattr(tn, "read_logits", lambda rec, crop: poor)
    r = tn.read_line(rgb, (40, 20, 280, 44), rec=("stub",), likely_calls=["K3ABC"])
    assert r is not None and r.prior_match is None and not r.confident


# --- doubtful lines read again in other boxes --------------------------------


def test_reread_boxes_trim_and_widen() -> None:
    boxes = tn.reread_boxes((100, 200, 300, 236), (256, 320, 3))
    assert (100, 209, 300, 236) in boxes  # a quarter off the top
    assert (100, 200, 300, 224) in boxes  # a third off the bottom
    assert (89, 200, 311, 236) in boxes  # the box itself, widened
    assert all(b[0] >= 0 and b[2] <= 320 for b in boxes)
    assert tn.reread_boxes((0, 0, 50, 10), (256, 320, 3)) == []  # too short


def _read(text: str, box: tuple[int, int, int, int], conf: float) -> tn.TextRead:
    return tn.TextRead(text, box, conf, math.log(conf) * len(text), 1.0, 1.0,
                       chars=(1.0,) * len(text))


def test_read_box_keeps_the_most_confident_reread(monkeypatch: pytest.MonkeyPatch) -> None:
    box = (100, 200, 300, 236)
    tight = (100, 209, 300, 236)
    reads = {box: _read("HKF A4G", box, 0.3), tight: _read("K1LNF DE KG2H", tight, 0.99)}
    monkeypatch.setattr(tn, "read_line", lambda rgb, b, rec, **kw: reads.get(b, _read("X", b, 0.1)))
    got = tn.read_box(np.zeros((256, 320, 3), np.uint8), box, ())
    assert (got.text, got.box, got.confident) == ("K1LNF DE KG2H", tight, True)


def test_a_reread_is_confident_only_well_above_the_line(monkeypatch: pytest.MonkeyPatch) -> None:
    box = (100, 200, 300, 236)
    tight = (100, 209, 300, 236)
    reads = {box: _read("HKF A4G", box, 0.3), tight: _read("K1LNF DE KG2H", tight, 0.95)}
    monkeypatch.setattr(tn, "read_line", lambda rgb, b, rec, **kw: reads.get(b, _read("X", b, 0.1)))
    got = tn.read_box(np.zeros((256, 320, 3), np.uint8), box, ())
    assert got.text == "K1LNF DE KG2H" and not got.confident  # shown, not trusted


def test_short_or_confident_reads_are_not_read_again(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def read_line(rgb, b, rec, **kw):
        calls.append(b)
        return _read("73", b, 0.3) if b[0] == 0 else _read("W1XYZ", b, 0.99)

    monkeypatch.setattr(tn, "read_line", read_line)
    tn.read_box(np.zeros((256, 320, 3), np.uint8), (0, 200, 40, 236), ())
    tn.read_box(np.zeros((256, 320, 3), np.uint8), (100, 200, 300, 236), ())
    assert len(calls) == 2


def _judged(monkeypatch: pytest.MonkeyPatch, audio_says: str, picture_says: str) -> float:
    """``line_probability`` of a clear "K1ABC" when the two extra reads say these."""
    def fake_logits(rec, x):
        return _logp(audio_says if not x[:4].any() else picture_says)

    monkeypatch.setattr(tn, "crop_line", lambda rgb, box, audio=None: np.ones((15, 32, 60)))
    monkeypatch.setattr(tn, "read_logits", fake_logits)
    read = _read("K1ABC", (0, 0, 60, 16), 0.93)
    return tn.line_probability(np.zeros((16, 60, 3), np.uint8), read, (), None)


def test_a_line_is_surer_when_the_audio_and_the_picture_agree(monkeypatch) -> None:
    both = _judged(monkeypatch, "K1ABC", "K1ABC")
    assert both > _judged(monkeypatch, "K1ABD", "K1ABC")
    assert both > _judged(monkeypatch, "K1ABC", "K1ABD")
    assert both > _judged(monkeypatch, "W9XYZ", "W9XYZ")


def test_the_judged_probability_replaces_the_confidence() -> None:
    from dataclasses import replace

    sure = _read("K1ABC", (0, 0, 60, 16), 0.99)
    assert sure.confident
    assert not replace(sure, right=0.5).confident
    assert replace(_read("K1ABC", (0, 0, 60, 16), 0.6), right=0.95).confident
    assert not replace(_read("K1A", (0, 0, 60, 16), 0.99), right=0.99).confident


@pytest.mark.parametrize("with_audio", [True, False])
def test_lines_are_judged_only_with_audio(monkeypatch, with_audio) -> None:
    det, rec = tn.load_weights()
    monkeypatch.setattr(tn, "detect_boxes", lambda det, rgb, audio=None: [(0, 0, 60, 16)])
    monkeypatch.setattr(tn, "read_line", lambda rgb, box, rec=None, **kw: _read("K1ABC", box, 0.8))
    monkeypatch.setattr(tn, "line_probability", lambda *a: 0.97)
    (read,) = tn.read_text(np.zeros((32, 64, 3), np.uint8), (det, rec), stacked=False,
                           reread=False, audio=object() if with_audio else None)
    assert read.right == (0.97 if with_audio else None)
    assert read.confident == with_audio
