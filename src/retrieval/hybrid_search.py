"""Merges vector search and BM25 keyword search via reciprocal rank fusion."""
import sqlite3

from config import HYBRID_CANDIDATES_PER_METHOD
from ingest import indexer
from ingest.embedder import embed

_RRF_K = 60


def hybrid_candidates(conn: sqlite3.Connection, query: str, top_n: int) -> list[int]:
    query_embedding = embed(query)
    vector_hits = indexer.vector_search(conn, query_embedding, HYBRID_CANDIDATES_PER_METHOD)
    vector_ranked_ids = [chunk_id for chunk_id, _distance in vector_hits]

    bm25, bm25_ids = indexer.load_bm25()
    bm25_ranked_ids = []
    if bm25 is not None:
        scores = bm25.get_scores(query.lower().split())
        ranked = sorted(zip(bm25_ids, scores), key=lambda pair: pair[1], reverse=True)
        bm25_ranked_ids = [chunk_id for chunk_id, score in ranked[:HYBRID_CANDIDATES_PER_METHOD] if score > 0]

    fused_scores: dict[int, float] = {}
    for rank, chunk_id in enumerate(vector_ranked_ids):
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (_RRF_K + rank)
    for rank, chunk_id in enumerate(bm25_ranked_ids):
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (_RRF_K + rank)

    ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    return ranked_ids[:top_n]
