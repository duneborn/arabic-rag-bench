"""Unit tests for Arabic + English normalization and tokenization."""

from __future__ import annotations

from arabic_rag_bench.normalize import normalize_text, strip_arabic_prefix, tokenize


def test_strip_diacritics_and_tatweel() -> None:
    noisy = "التَّشْكِيلُ العَـرَبِيُّ"
    assert normalize_text(noisy, arabic_norm=True) == "التشكيل العربي"


def test_alef_teh_marbuta_and_alef_maksura_normalization() -> None:
    assert normalize_text("أحمد إلى آفاق أخرى مدرسة", arabic_norm=True) == "احمد الي افاق اخري مدرسه"


def test_eastern_arabic_digits_normalized() -> None:
    assert normalize_text("تكلفة ١٥٠٠ دولار و٢٥٦ رمزا", arabic_norm=True) == "تكلفه 1500 دولار و256 رمزا"


def test_raw_mode_preserves_diacritics_and_variants() -> None:
    noisy = "أَبُوظَبِي"
    assert normalize_text(noisy, arabic_norm=False) == "أَبُوظَبِي"


def test_light_prefix_stripping_preserves_short_words() -> None:
    assert strip_arabic_prefix("والذكاء") == "ذكاء"
    assert strip_arabic_prefix("الذكاء") == "ذكاء"
    assert strip_arabic_prefix("ال") == "ال"
    assert strip_arabic_prefix("python") == "python"


def test_bilingual_code_switched_tokenization() -> None:
    tokens = tokenize("رُخْصَةُ AI Licence في DIFC ١٥٠٠!", arabic_norm=True)
    assert tokens == ["رخصه", "ai", "licence", "في", "difc", "1500"]
