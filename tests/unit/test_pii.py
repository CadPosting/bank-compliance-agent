"""M2 Part A unit tests for ``app/pii.py`` (TDD 6 patterns).

Each pattern: grouped and ungrouped forms; valid and invalid checksums
(both masked, because masking is by shape); short numbers such as article
numbers left alone.
"""

from __future__ import annotations

import pytest

from app.pii import mask_pii


@pytest.mark.parametrize(
    ("text", "token"),
    [
        # TCKN: 11 digits, first not 0. Valid and invalid checksums,
        # ungrouped and grouped (TDD 6 allows spaces, dots and dashes).
        ("12345678901", "[TCKN]"),
        ("10000000001", "[TCKN]"),  # invalid checksum, still masked
        ("no: 12345678901 burada", "no: [TCKN] burada"),
        ("123 456 789 01", "[TCKN]"),
        ("100 000 000 01", "[TCKN]"),  # invalid checksum, grouped
        # TCKN-like starting with 0 is not a TCKN, but is a phone shape.
        # IBAN: TR + 24 digits, ungrouped, and grouped with spaces, dots
        # or dashes.
        ("TR330006100519786457841326", "[IBAN]"),
        ("TR33 0006 1005 1978 6457 8413 26", "[IBAN]"),
        ("TR33.0006.1005.1978.6457.8413.26", "[IBAN]"),
        ("TR33-0006-1005-1978-6457-8413-26", "[IBAN]"),
        ("TR00 1111 2222 3333 4444 5555 66", "[IBAN]"),  # invalid, masked
        # CARD: 13-19 digits, grouped and ungrouped. Groups of 3-6 digits
        # (round-3 finding: 3-digit groups such as 4111 111 111 111 1111
        # are cards too; groups of 1-2 digits never form one).
        ("4024007109234567", "[CARD]"),
        ("4024 0071 0923 4567", "[CARD]"),
        ("4024-0071-0923-4567", "[CARD]"),
        ("5555 5555 5555 4444 999", "[CARD]"),  # 19 digits
        ("4111 111111 11111", "[CARD]"),  # 4-6-5 grouping, 15 digits
        ("3782 822463 10005", "[CARD]"),  # Amex-style 4-6-5, 15 digits
        ("378282246310005", "[CARD]"),  # same, unbroken
        ("4111 111 111 111 1111", "[CARD]"),  # 3-digit groups, 17 digits
        ("4111-1111-1111-1111", "[CARD]"),  # dash grouping
        ("4111.1111.1111.1111", "[CARD]"),  # dot grouping
        # PHONE: +90 / 0090 / 0 / none, then 5xx, any grouping.
        ("0532 123 45 67", "[PHONE]"),
        ("+90 532 123 45 67", "[PHONE]"),
        ("0090 532 123 45 67", "[PHONE]"),
        ("5321234567", "[PHONE]"),
        ("+90 (532) 123-4567", "[PHONE]"),
        ("+905321234567", "[PHONE]"),
        ("tel 05321234567 arama", "tel [PHONE] arama"),
        # EMAIL
        ("yaziniz@ornek.com", "[EMAIL]"),
        ("mail: a.b+c@ornek-dernek.org.tr", "mail: [EMAIL]"),
    ],
)
def test_masks_each_pattern(text: str, token: str) -> None:
    assert mask_pii(text) == token


@pytest.mark.parametrize(
    "text",
    [
        "Madde 12",  # article number
        "Yönetmelik 45",  # short number
        "1. madde 2. fıkra",  # ordinals
        "2024 yılı",  # year-like
        "Madde 12 ve 34",  # two short numbers
    ],
)
def test_leaves_short_numbers_alone(text: str) -> None:
    assert mask_pii(text) == text


def test_leaves_text_without_pii_alone() -> None:
    text = "Bankacılık mevzuatı hakkında soru."
    assert mask_pii(text) == text


def test_masks_multiple_values_in_one_text() -> None:
    text = "TCKN 12345678901, tel 0532 123 45 67, mail a@b.com"
    assert mask_pii(text) == "TCKN [TCKN], tel [PHONE], mail [EMAIL]"


def test_11_digit_run_is_tckn_not_card() -> None:
    # An 11-digit run must not be eaten as a 13-19 digit card.
    assert mask_pii("12345678901") == "[TCKN]"


def test_20_digit_run_is_left_alone() -> None:
    # Outside every shape (not TCKN, not a card, not a phone).
    assert mask_pii("12345678901234567890") == "12345678901234567890"


def test_two_digit_groups_are_not_a_card() -> None:
    # Card false positive (review finding): pairs of two-digit groups are
    # not a card shape (groups of 1-2 digits never form one), and no
    # 11-digit TCKN fits either.
    text = "Madde 12 34 56 78 90 12 34"
    assert mask_pii(text) == text


def test_article_and_paragraph_numbers_untouched() -> None:
    # The original false positive this fix must not regress.
    assert mask_pii("Madde 7 fıkra 2") == "Madde 7 fıkra 2"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TR33 0006 1005 1978 6457 8413 26 2024", "[IBAN] 2024"),
        ("12345678901 2024", "[TCKN] 2024"),
        ("4111 1111 1111 1111 12", "[CARD] 12"),
        ("4111 1111 1111 1111 2024", "[CARD] 2024"),
        ("123 456 789 01", "[TCKN]"),
        ("123 45 67 89 01", "[TCKN]"),
    ],
)
def test_identifier_followed_by_another_number_is_still_masked(text: str, expected: str) -> None:
    # Codex M2-A round 4: a trailing number must not block masking.
    assert mask_pii(text) == expected


def test_two_cards_in_a_row_are_both_masked() -> None:
    assert mask_pii("4111 1111 1111 1111 4111 1111 1111 1111") == "[CARD] [CARD]"
