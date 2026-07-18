"""Top-level retrieval: hybrid search candidates -> Claude rerank -> final chunks."""
from config import FINAL_TOP_K, RERANK_CANDIDATE_COUNT
from ingest import indexer
from retrieval.hybrid_search import hybrid_candidates
from retrieval.rerank import rerank


def retrieve(query: str) -> list[dict]:
    conn = indexer.connect()
    try:
        candidate_ids = hybrid_candidates(conn, query, RERANK_CANDIDATE_COUNT)
        candidates = list(indexer.get_chunks(conn, candidate_ids).values())
    finally:
        conn.close()

    return rerank(query, candidates, FINAL_TOP_K)
