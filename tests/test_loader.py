"""Batching helpers. Formerly import-time self-tests in floorist.g2.loader."""

from floorist.g2.loader import chunked, prefetch


def test_chunked():
    assert list(chunked('abc', 2)) == [('a', 'b'), ('c',)]


def test_prefetch():
    assert list(prefetch(iter(x := []))) == list(x)
    assert list(prefetch(iter(x := range(7*3)))) == list(x)
