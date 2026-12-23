"""PII masking at the API/CLI boundary (TDD 1.4, section 6).

``mask_pii`` is a plain function, not a graph node. It runs before the text
reaches the graph, the checkpointer, traces or logs, so raw personal data
never enters the system. Masking is by shape, not by checksum: mistyped
numbers are masked too. Best effort — it lowers risk but cannot prove all
personal data is gone.

Patterns and tokens (TDD 6):

- ``[TCKN]``  — 11 digits, first not 0 (Turkish national id)
- ``[IBAN]``  — ``TR`` + 24 digits, grouped or not
- ``[CARD]``  — 13–19 digits: groups of 3–6 digits or one unbroken run
- ``[PHONE]`` — ``+90``/``0090``/``0``/none, then ``5xx``, any grouping
- ``[EMAIL]`` — a plain email address

Short numbers such as article numbers (``Madde 12``) are left alone.
"""

from __future__ import annotations

import re
from collections.abc import Callable

# Order matters (TDD 6): IBAN first so its ``TR`` + 24-digit shape is never
# split; PHONE before CARD so a prefixed 10-digit number
# (``0090 532 123 45 67``) is a phone, not a card; CARD before TCKN so a
# 13-19 digit card is never partially eaten as an 11-digit TCKN (and a card
# replaced by its token lets a neighbouring TCKN match cleanly); TCKN last of
# the digit shapes. One space, dot or dash is allowed between digit groups.
# The lookarounds reject a neighbouring digit or separator+digit, so a longer
# run (``Madde 12 34 56 78 90 12 34``) is never partially masked. The card
# shape is groups of 3-6 digits (round-3 finding: 3-digit groups such as
# ``4111 111 111 111 1111`` are cards too) or one unbroken 13-19 digit run;
# groups of 1-2 digits never form a card, so article numbers such as
# ``Madde 12 34 56 78 90 12 34`` stay untouched. ``_mask_card`` masks only
# when the whole run holds 13-19 digits, so unrelated short numbers are not
# joined and longer runs are not clipped.
_IBAN = re.compile(r"\bTR(?:[ .\-]?\d){24}(?!\d)")
_PHONE = re.compile(r"(?<![\d+])(?:\+90|0090|0)?[ .\-/()]{0,2}5\d{2}(?:[ .\-/()]{0,2}\d){7}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d{3,6}(?:[ .\-]\d{3,6})+|\d{13,19})(?!\d)")
# TCKN: 11 digits unbroken, or the usual 3-3-3-2 / 3-2-2-2-2 groupings. Whole
# groups only, so 2-digit runs like "Madde 12 34 56 78 90 12 34" never match,
# and a following number ("12345678901 2024") does not block the match.
_TCKN = re.compile(
    r"(?<!\d)(?:[1-9]\d{10}"
    r"|[1-9]\d{2}[ .\-]\d{3}[ .\-]\d{3}[ .\-]\d{2}"
    r"|[1-9]\d{2}[ .\-]\d{2}[ .\-]\d{2}[ .\-]\d{2}[ .\-]\d{2})(?!\d)"
)
_EMAIL = re.compile(r"[A-Za-z0-9_.+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")


def _mask_card(match: re.Match[str]) -> str:
    """Mask a card-shaped run only when it holds 13-19 digits (TDD 6).

    The grouped card shape accepts 3-6 digit groups, so a candidate can be
    shorter or longer than a card; anything outside 13-19 digits is left
    exactly as it was.
    """
    text = match.group()
    groups = re.findall(r"\d+", text)
    # A following number can be swallowed as an extra group ("4111 1111 1111
    # 1111 2024"). Drop trailing groups until the run fits, then mask only that
    # prefix and keep the rest as it was.
    for keep in range(len(groups), 0, -1):
        digits = sum(len(g) for g in groups[:keep])
        if 13 <= digits <= 19:
            cut = 0
            for g in groups[:keep]:
                cut = text.index(g, cut) + len(g)
            # The rest may hold another card ("<card> <card>"): scan it too.
            return "[CARD]" + _CARD.sub(_mask_card, text[cut:])
    return text


_PATTERNS: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    (_IBAN, "[IBAN]"),
    (_PHONE, "[PHONE]"),
    (_CARD, _mask_card),
    (_TCKN, "[TCKN]"),
    (_EMAIL, "[EMAIL]"),
)


def mask_pii(text: str) -> str:
    """Replace every personal-data shape in ``text`` with its token."""
    for pattern, token in _PATTERNS:
        text = pattern.sub(token, text)
    return text
