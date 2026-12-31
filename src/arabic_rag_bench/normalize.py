"""Bilingual Arabic and English text normalization and tokenization."""

from __future__ import annotations

import re
import unicodedata

# Arabic diacritics (tashkeel), harakat, and tatweel (kashida)
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_NON_WORD_RE = re.compile(r"[^\w\u0600-\u06FF]+", re.UNICODE)

_ARABIC_CHAR_MAP = str.maketrans(
    {
        "\u0622": "\u0627",  # آ -> ا
        "\u0623": "\u0627",  # أ -> ا
        "\u0625": "\u0627",  # إ -> ا
        "\u0671": "\u0627",  # ٱ -> ا
        "\u0649": "\u064A",  # ى -> ي
        "\u0629": "\u0647",  # ة -> ه
        "\u0660": "0",
        "\u0661": "1",
        "\u0662": "2",
        "\u0663": "3",
        "\u0664": "4",
        "\u0665": "5",
        "\u0666": "6",
        "\u0667": "7",
        "\u0668": "8",
        "\u0669": "9",
    }
)

# Common Arabic definite article & proclitic prefixes for lightweight stemming
_ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


def strip_arabic_prefix(token: str) -> str:
    """Strip common Arabic proclitics/definite article while preserving short roots."""
    if len(token) <= 3 or not ("\u0600" <= token[0] <= "\u06FF"):
        return token
    for prefix in _ARABIC_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix) :]
    return token


def normalize_text(text: str, *, arabic_norm: bool = True) -> str:
    """Normalize English and Arabic text for retrieval and groundedness scoring.

    When ``arabic_norm=True``:
    - Applies Unicode NFC normalization and lowercasing.
    - Strips Arabic diacritics (tashkeel) and tatweel (kashida).
    - Normalizes Alef variants (أ/إ/آ -> ا), Alef Maksura (ى -> ي), Teh Marbuta (ة -> ه).
    - Converts Eastern Arabic digits (٠-٩) to ASCII digits (0-9).
    """
    cleaned = unicodedata.normalize("NFC", text).lower()
    if arabic_norm:
        cleaned = _ARABIC_DIACRITICS_RE.sub("", cleaned)
        cleaned = cleaned.translate(_ARABIC_CHAR_MAP)
    return cleaned


def tokenize(
    text: str,
    *,
    arabic_norm: bool = True,
    light_stem: bool = True,
) -> list[str]:
    """Tokenize bilingual Arabic/English text into normalized terms."""
    cleaned = normalize_text(text, arabic_norm=arabic_norm)
    raw_tokens = [tok for tok in _NON_WORD_RE.split(cleaned) if tok]
    if arabic_norm and light_stem:
        return [strip_arabic_prefix(tok) for tok in raw_tokens]
    return raw_tokens
