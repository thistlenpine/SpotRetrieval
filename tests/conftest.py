"""Shared test setup: dummy env vars so module-level API clients can be
constructed without real credentials, plus a per-test isolated data dir."""
import os

os.environ.setdefault("ANTHROPIC_API_KEY", "test-anthropic-key")
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434")
os.environ.setdefault("EMBEDDING_MODEL", "test-embed-model")
os.environ.setdefault("GENERATION_MODEL", "test-generation-model")
os.environ.setdefault("RERANK_MODEL", "test-rerank-model")

import pytest  # noqa: E402


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    """Point storage paths at a throwaway directory for this test.

    Each consumer module did `from config import X_PATH`, binding its own
    name to the original value, so the paths must be patched on each
    importing module rather than on config itself.
    """
    from ingest import indexer, pipeline

    data_dir = tmp_path / "data"
    sqlite_path = data_dir / "index.sqlite"
    bm25_path = data_dir / "bm25_index.pkl"
    state_path = data_dir / "ingestion_state.json"

    monkeypatch.setattr(indexer, "SQLITE_DB_PATH", sqlite_path)
    monkeypatch.setattr(indexer, "BM25_INDEX_PATH", bm25_path)
    monkeypatch.setattr(indexer, "EMBEDDING_DIM", 4)
    monkeypatch.setattr(pipeline, "INGESTION_STATE_PATH", state_path)
    return data_dir
