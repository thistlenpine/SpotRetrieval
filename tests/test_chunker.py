from ingest import chunker
from ingest.chunker import chunk_document


def test_empty_text_returns_no_chunks():
    assert chunk_document("   \n  ", "p", "label", "link") == []


def test_short_text_single_chunk():
    chunks = chunk_document("hello world", "p", "label", "link")
    assert len(chunks) == 1
    c = chunks[0]
    assert c.text == "hello world"
    assert c.chunk_index == 0
    assert c.source_path == "p"
    assert c.source_label == "label"
    assert c.source_link == "link"


def test_strips_surrounding_whitespace():
    chunks = chunk_document("  hi  ", "p", "l", "k")
    assert chunks[0].text == "hi"


def test_chunking_respects_size_and_overlap(monkeypatch):
    monkeypatch.setattr(chunker, "CHUNK_SIZE_CHARS", 10)
    monkeypatch.setattr(chunker, "CHUNK_OVERLAP_CHARS", 4)
    text = "0123456789abcdef"  # 16 chars, step = 10 - 4 = 6

    chunks = chunk_document(text, "p", "label", "link")

    assert [c.text for c in chunks] == ["0123456789", "6789abcdef", "cdef"]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_chunk_metadata_is_carried_on_every_chunk(monkeypatch):
    monkeypatch.setattr(chunker, "CHUNK_SIZE_CHARS", 5)
    monkeypatch.setattr(chunker, "CHUNK_OVERLAP_CHARS", 0)
    chunks = chunk_document("0123456789", "src/path", "label", "http://link")

    assert all(c.source_path == "src/path" for c in chunks)
    assert all(c.source_label == "label" for c in chunks)
    assert all(c.source_link == "http://link" for c in chunks)
