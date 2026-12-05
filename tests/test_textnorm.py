"""Tests for text normalization, query parsing, and chunking."""

from __future__ import annotations

import re
import unicodedata

from mediadig import textnorm


def _ref_normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.compile(r"[\W_]+").sub(" ", s.casefold()).strip()


def test_normalize_parity_ascii_and_unicode() -> None:
    samples = [
        "",
        "   ---___   ",
        "Hello, World! 123_456",
        "ALL CAPS & Symbols: $100 / 50%",
        "Příliš žluťoučký kůň úpěl ďábelské ódy",
        "Café naïve résumé",
        "Straße vs STRASSE",
        "line1\n\tline2\r\nline3",
    ]
    for s in samples:
        assert textnorm.normalize(s) == _ref_normalize(s)


def test_normalize_apostrophes() -> None:
    assert textnorm.normalize("don't panic") == "dont panic"
    assert textnorm.normalize("it\u2019s o'clock 'quoted'") == "its oclock quoted"
    # NFC and NFD diacritics before an apostrophe must normalize identically
    assert textnorm.normalize("č's") == textnorm.normalize("c\u030c's") == "cs"


def test_parse_query_kind_words_and_stopwords() -> None:
    # Trailing type words restrict kinds
    q = textnorm.parse_query("funny cat on the table vid")
    assert q.kinds == frozenset({"video"})
    assert q.text == "funny cat on the table"
    assert q.terms == ["funny", "cat", "table"]

    q2 = textnorm.parse_query("kočka fotky")
    assert q2.kinds == frozenset({"image"})
    assert q2.terms == ["kocka"]

    # Multiple trailing type words combine
    q_multi = textnorm.parse_query("funny cat img vid")
    assert q_multi.kinds == frozenset({"image", "video"})
    assert q_multi.text == "funny cat"

    # Leading or middle type nouns stay ordinary words ("video game meme", "doc brown")
    for phrase in ("video game meme", "doc brown", "photo booth", "when the video game loads"):
        q_ord = textnorm.parse_query(phrase)
        assert q_ord.kinds == frozenset(), phrase

    # Czech and English stopwords stripped (and stray 'de' removed)
    assert "de" not in textnorm.STOPWORDS
    q_cz = textnorm.parse_query("když už tam byl ten pes")
    assert q_cz.terms == ["tam", "pes"]

    # Contractions do not produce a stray single-letter "t" term
    q_contr = textnorm.parse_query("don't panic")
    assert q_contr.terms == ["panic"]

    # All-stopword query keeps original words
    q4 = textnorm.parse_query("to be or not to be")
    assert q4.terms == ["to", "be", "or", "not"]


def test_chunk_text_overlap_and_whitespace() -> None:
    text = " ".join(f"word{i}" for i in range(400))
    chunks = textnorm.chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 5
    assert all("\n" not in c and "  " not in c for c in chunks)
    # Adjacent chunks overlap
    assert chunks[0].split()[-1] in chunks[1]
