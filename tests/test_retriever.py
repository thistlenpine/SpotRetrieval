import pytest

from retrieval import retriever


class FakeConn:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_retrieve_orchestrates_hybrid_search_and_rerank(monkeypatch):
    conn = FakeConn()
    monkeypatch.setattr(retriever.indexer, "connect", lambda: conn)
    monkeypatch.setattr(retriever, "hybrid_candidates", lambda conn, query, top_n: [1, 2])
    monkeypatch.setattr(
        retriever.indexer,
        "get_chunks",
        lambda conn, ids: {1: {"id": 1, "text": "a"}, 2: {"id": 2, "text": "b"}},
    )

    captured = {}

    def fake_rerank(query, candidates, top_k):
        captured["query"] = query
        captured["candidates"] = candidates
        captured["top_k"] = top_k
        return candidates[:1]

    monkeypatch.setattr(retriever, "rerank", fake_rerank)

    result = retriever.retrieve("what is x")

    assert len(result) == 1
    assert captured["query"] == "what is x"
    assert {c["id"] for c in captured["candidates"]} == {1, 2}
    assert conn.closed is True


def test_retrieve_closes_connection_even_when_search_raises(monkeypatch):
    conn = FakeConn()
    monkeypatch.setattr(retriever.indexer, "connect", lambda: conn)

    def boom(conn, query, top_n):
        raise RuntimeError("search failed")

    monkeypatch.setattr(retriever, "hybrid_candidates", boom)

    with pytest.raises(RuntimeError):
        retriever.retrieve("q")

    assert conn.closed is True
