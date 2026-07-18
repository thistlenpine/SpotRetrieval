"""Persists chunks + embeddings to sqlite-vec and rebuilds the BM25 keyword index."""
import pickle
import sqlite3

import sqlite_vec
from rank_bm25 import BM25Okapi

from config import BM25_INDEX_PATH, EMBEDDING_DIM, SQLITE_DB_PATH
from ingest.chunker import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,
    source_label TEXT NOT NULL,
    source_link TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_source_path ON chunks(source_path);
"""


def connect() -> sqlite3.Connection:
    SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.executescript(_SCHEMA)
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{EMBEDDING_DIM}])"
    )
    conn.commit()
    return conn


def delete_source(conn: sqlite3.Connection, source_path: str) -> None:
    ids = [row[0] for row in conn.execute(
        "SELECT id FROM chunks WHERE source_path = ?", (source_path,)
    )]
    for chunk_id in ids:
        conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (chunk_id,))
    conn.execute("DELETE FROM chunks WHERE source_path = ?", (source_path,))
    conn.commit()


def add_chunks(conn: sqlite3.Connection, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    for chunk, embedding in zip(chunks, embeddings):
        cursor = conn.execute(
            "INSERT INTO chunks (source_path, source_label, source_link, chunk_index, text) "
            "VALUES (?, ?, ?, ?, ?)",
            (chunk.source_path, chunk.source_label, chunk.source_link, chunk.chunk_index, chunk.text),
        )
        chunk_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
            (chunk_id, sqlite_vec.serialize_float32(embedding)),
        )
    conn.commit()


def vector_search(conn: sqlite3.Connection, query_embedding: list[float], top_k: int) -> list[tuple[int, float]]:
    rows = conn.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        (sqlite_vec.serialize_float32(query_embedding), top_k),
    ).fetchall()
    return [(row[0], row[1]) for row in rows]


def get_chunks(conn: sqlite3.Connection, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT id, source_path, source_label, source_link, chunk_index, text "
        f"FROM chunks WHERE id IN ({placeholders})",
        ids,
    ).fetchall()
    return {
        row[0]: {
            "id": row[0],
            "source_path": row[1],
            "source_label": row[2],
            "source_link": row[3],
            "chunk_index": row[4],
            "text": row[5],
        }
        for row in rows
    }


def rebuild_bm25(conn: sqlite3.Connection) -> None:
    rows = conn.execute("SELECT id, text FROM chunks").fetchall()
    ids = [row[0] for row in rows]
    tokenized = [row[1].lower().split() for row in rows]
    bm25 = BM25Okapi(tokenized) if tokenized else None
    BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": ids}, f)


def load_bm25():
    if not BM25_INDEX_PATH.exists():
        return None, []
    with open(BM25_INDEX_PATH, "rb") as f:
        data = pickle.load(f)
    return data["bm25"], data["ids"]
