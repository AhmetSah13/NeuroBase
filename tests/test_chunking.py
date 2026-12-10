import pytest

from neurobase.chunking import split_pages, split_text
from neurobase.extraction import PageText


def test_short_text_is_one_chunk():
    assert split_text("  hello  ", 100, 10) == ["hello"]


def test_blank_text_has_no_chunks():
    assert split_text(" \n ", 100, 10) == []


def test_chunks_respect_size_overlap_and_lose_no_words():
    words = [f"word{i}" for i in range(500)]
    chunks = split_text(" ".join(words), 200, 40)
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert {w for chunk in chunks for w in chunk.split()} == set(words)
    assert set(chunks[0].split()) & set(chunks[1].split())


def test_text_without_separators_terminates():
    assert "".join(split_text("x" * 950, 100, 0)) == "x" * 950


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        split_text("abc", 100, 60)


def test_pages_are_kept_separate():
    chunks = split_pages([PageText("one", 1), PageText("", 2), PageText("three", 3)], 100, 10)
    assert [(c.ordinal, c.page, c.text) for c in chunks] == [(0, 1, "one"), (1, 3, "three")]
