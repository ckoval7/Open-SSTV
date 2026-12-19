# SPDX-License-Identifier: GPL-3.0-or-later
"""The grammar of text on SSTV pictures: callsigns, grids, reports, words.

Text read off a noisy picture is ambiguous (0/O, 1/I, 5/S, 8/B), and the
same few kinds of token cover most of what stations write. This module
classifies tokens and scores how plausible a reading is, so a recogniser
can prefer ``K1FRA`` over ``KIFRA`` and ``FN42`` over ``FN4Z``.

Callsigns follow the ITU structure (Radio Regulations Art. 19): a prefix of
one or two characters (or three when the second is a digit, as ``HB9``),
then one digit, then a suffix of one to four characters that starts and
ends with a letter (ITU permits digits inside; leading ones are not seen).
A portable or country indicator may follow after ``/``. No callsign starts
with Q (reserved for Q codes), 0 or 1.

Zero is often written slashed (Ø); ``normalize`` folds it to 0 so that
comparisons treat both alike.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_CALL = re.compile(
    r"^(?:[A-PR-Z][A-Z0-9]?|[2-9][A-Z]|[A-PR-Z][0-9][A-Z]?)"  # prefix
    r"[0-9]"                                                  # call-area digit
    r"[A-Z](?:[A-Z0-9]{0,2}[A-Z])?"                            # suffix: letters, may hold a digit
    r"(?:/(?:P|M|MM|AM|QRP|[0-9]|[A-Z0-9]{1,4}))?$"
)
_GRID = re.compile(r"^[A-R]{2}[0-9]{2}(?:[A-X]{2})?$", re.I)
_REPORT = re.compile(r"^(?:[1-5][1-9][1-9]?|5X9|5NN|[+-][0-9]{1,2})$")
_DATE = re.compile(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$")
_TIME = re.compile(r"^\d{4}(?:Z|UTC)?$")

KEYWORDS = frozenset({
    "CQ", "DE", "DX", "SSTV", "TNX", "TU", "73", "88", "UR", "RST", "RSV", "RPT", "QSO", "QSL",
    "QTH", "OP", "NAME", "GRID", "FER", "ES", "HI", "PSE", "K", "KN", "SK", "BK", "ANT", "RIG",
    "PWR", "WX", "UTC", "GL", "GM", "GA", "GE", "BEST", "NICE", "PIC", "TEST", "MMSSTV",
    "TO", "FROM", "AND", "THE", "VER", "OPEN-SSTV",
})

# Characters a noisy picture confuses; used to propose repairs.
CONFUSABLE = {
    "0": "OØDQ", "O": "0ØDQ", "Ø": "0O", "1": "IL7", "I": "1L", "L": "1I", "5": "S", "S": "5",
    "8": "B", "B": "8", "2": "Z", "Z": "2", "6": "G", "G": "6", "4": "A", "A": "4", "7": "T1",
    "T": "7", "U": "V", "V": "U", "M": "N", "N": "M", "E": "F", "F": "E", "C": "G",
}


def normalize(s: str) -> str:
    """Upper case, slashed zero to 0, single spaces."""
    return " ".join(s.upper().replace("Ø", "0").replace("∅", "0").split())


def is_callsign(token: str) -> bool:
    t = normalize(token)
    if not _CALL.match(t):
        return False
    base = t.split("/")[0]
    # A suffix of digits only, or a long run of digits, is a number, not a call.
    return sum(c.isdigit() for c in base) <= 3


def is_partial_callsign(token: str, *, anchored: bool = False) -> bool:
    """True when ``token`` has unsure characters marked "?" (at most half of
    it) and some letter or digit in their place makes it a callsign.

    A sure digit must remain (every call has one; with the digit unsure,
    any word fits), unless ``anchored``: the word stands where a call
    goes, after CQ or next to DE (``call_words``).
    """
    t = normalize(token)
    k = t.count("?")
    if k == 0 or 2 * k > len(t) or k > 4:
        return False
    if not anchored and not any(c.isdigit() for c in t):
        return False
    for fill in range(2**k):
        out, bit = [], 0
        for c in t:
            if c == "?":
                out.append("0" if fill >> bit & 1 else "A")
                bit += 1
            else:
                out.append(c)
        if is_callsign("".join(out)):
            return True
    return False


def call_words(text: str) -> list[tuple[int, str]]:
    """``(character offset, word)`` for each callsign in ``text``, including
    ones with unsure characters marked "?" (``is_partial_callsign``)."""
    words = text.split(" ")
    out, pos = [], 0
    for i, w in enumerate(words):
        prev = normalize(words[i - 1]) if i else ""
        nxt = normalize(words[i + 1]) if i + 1 < len(words) else ""
        anchored = prev in ("DE", "CQ") or nxt == "DE"
        if w and (is_callsign(w) or is_partial_callsign(w, anchored=anchored)):
            out.append((pos, w))
        pos += len(w) + 1
    return out


def has_unsure(call: str) -> bool:
    """True when ``call`` still holds a "?" for a character the text reader
    was unsure of: the operator must fix it before the contact is logged."""
    return "?" in call


@dataclass(frozen=True)
class Token:
    text: str
    kind: str  # "call", "grid", "report", "keyword", "date", "time", "word", "junk"


def classify(token: str) -> Token:
    t = normalize(token).strip(".,!?:;\"'()")
    if not t:
        return Token(token, "junk")
    if t in KEYWORDS:
        return Token(t, "keyword")
    if _GRID.match(t):
        return Token(t, "grid")
    if is_callsign(t):
        return Token(t, "call")
    if _REPORT.match(t):
        return Token(t, "report")
    if _DATE.match(t):
        return Token(t, "date")
    if _TIME.match(t):
        return Token(t, "time")
    if t.isalpha():
        return Token(t, "word")
    return Token(t, "junk")


def tokens(text: str) -> list[Token]:
    return [classify(w) for w in normalize(text).split()]


# Log-prior per token kind: how much a reading is worth if a token parses as
# that kind. Words are plausible (captions), junk is what noise reads as.
_KIND_SCORE = {"call": 2.0, "keyword": 1.5, "grid": 1.5, "report": 1.0, "date": 1.0, "time": 0.8,
               "word": 0.3, "junk": -2.0}


def score(text: str) -> float:
    """Plausibility of a whole reading (higher is better), per token on average."""
    ts = tokens(text)
    if not ts:
        return 0.0
    return sum(_KIND_SCORE[t.kind] for t in ts) / len(ts)


def repairs(token: str, max_edits: int = 2) -> list[str]:
    """Callsign readings reachable by swapping up to ``max_edits`` confusable characters."""
    t = normalize(token)
    out: set[str] = set()
    frontier = {t}
    for _ in range(max_edits):
        nxt = set()
        for s in frontier:
            for i, c in enumerate(s):
                for r in CONFUSABLE.get(c, ""):
                    cand = normalize(s[:i] + r + s[i + 1:])
                    nxt.add(cand)
        frontier = nxt
        out |= {s for s in nxt if is_callsign(s)}
    if is_callsign(t):
        out.add(t)
    return sorted(out)


__all__ = ["CONFUSABLE", "KEYWORDS", "Token", "classify", "is_callsign", "normalize", "repairs",
           "score", "tokens"]
