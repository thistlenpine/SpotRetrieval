from retrieval import hybrid_search


def test_hybrid_candidates_fuses_vector_and_bm25_via_rrf(monkeypatch):
    monkeypatch.setattr(hybrid_search, "embed", lambda query: [0.0])
    monkeypatch.setattr(
        hybrid_search.indexer, "vector_search", lambda conn, qe, k: [(1, 0.1), (2, 0.2), (3, 0.3)]
    )

    class FakeBM25:
        def get_scores(self, tokens):
            return [5.0, 1.0, 0.0]  # aligned with bm25_ids order [3, 1, 2]

    monkeypatch.setattr(hybrid_search.indexer, "load_bm25", lambda: (FakeBM25(), [3, 1, 2]))

    result = hybrid_search.hybrid_candidates(conn=None, query="test", top_n=3)

    # id 1: vector rank 0 + bm25 rank 1; id 3: vector rank 2 + bm25 rank 0 -> id 1 edges out id 3
    assert result[0] == 1
    assert set(result) == {1, 2, 3}


def test_hybrid_candidates_respects_top_n(monkeypatch):
    monkeypatch.setattr(hybrid_search, "embed", lambda query: [0.0])
    monkeypatch.setattr(
        hybrid_search.indexer, "vector_search", lambda conn, qe, k: [(i, 0.0) for i in range(10)]
    )
    monkeypatch.setattr(hybrid_search.indexer, "load_bm25", lambda: (None, []))

    result = hybrid_search.hybrid_candidates(conn=None, query="q", top_n=3)

    assert len(result) == 3


def test_hybrid_candidates_ignores_non_positive_bm25_scores(monkeypatch):
    monkeypatch.setattr(hybrid_search, "embed", lambda query: [0.0])
    monkeypatch.setattr(hybrid_search.indexer, "vector_search", lambda conn, qe, k: [])

    class FakeBM25:
        def get_scores(self, tokens):
            return [0.0, -1.0, 2.0]

    monkeypatch.setattr(hybrid_search.indexer, "load_bm25", lambda: (FakeBM25(), [10, 11, 12]))

    result = hybrid_search.hybrid_candidates(conn=None, query="q", top_n=5)

    assert result == [12]


def test_hybrid_candidates_handles_no_bm25_index(monkeypatch):
    monkeypatch.setattr(hybrid_search, "embed", lambda query: [0.0])
    monkeypatch.setattr(hybrid_search.indexer, "vector_search", lambda conn, qe, k: [(7, 0.5)])
    monkeypatch.setattr(hybrid_search.indexer, "load_bm25", lambda: (None, []))

    result = hybrid_search.hybrid_candidates(conn=None, query="q", top_n=5)

    assert result == [7]


def test_hybrid_candidates_passes_query_embedding_to_vector_search(monkeypatch):
    monkeypatch.setattr(hybrid_search, "embed", lambda query: [query, "embedded"])
    captured = {}

    def fake_vector_search(conn, query_embedding, k):
        captured["query_embedding"] = query_embedding
        captured["k"] = k
        return []

    monkeypatch.setattr(hybrid_search.indexer, "vector_search", fake_vector_search)
    monkeypatch.setattr(hybrid_search.indexer, "load_bm25", lambda: (None, []))

    hybrid_search.hybrid_candidates(conn=None, query="hello", top_n=5)

    assert captured["query_embedding"] == ["hello", "embedded"]
