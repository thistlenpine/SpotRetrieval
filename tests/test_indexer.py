from ingest import indexer
from ingest.chunker import Chunk


def _chunk(path, index, text):
    return Chunk(
        text=text,
        source_path=path,
        source_label=f"label-{path}",
        source_link=f"link-{path}",
        chunk_index=index,
    )


def test_add_chunks_and_get_chunks_roundtrip(isolated_data_dir):
    conn = indexer.connect()
    try:
        chunks = [_chunk("doc1", 0, "first chunk"), _chunk("doc1", 1, "second chunk")]
        embeddings = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        indexer.add_chunks(conn, chunks, embeddings)

        ids = [row[0] for row in conn.execute("SELECT id FROM chunks ORDER BY id")]
        assert len(ids) == 2

        fetched = indexer.get_chunks(conn, ids)
        assert fetched[ids[0]]["text"] == "first chunk"
        assert fetched[ids[0]]["source_label"] == "label-doc1"
        assert fetched[ids[1]]["chunk_index"] == 1
    finally:
        conn.close()


def test_get_chunks_with_empty_ids_returns_empty_dict(isolated_data_dir):
    conn = indexer.connect()
    try:
        assert indexer.get_chunks(conn, []) == {}
    finally:
        conn.close()


def test_delete_source_removes_chunks_and_vectors(isolated_data_dir):
    conn = indexer.connect()
    try:
        chunks = [_chunk("doc1", 0, "remove me"), _chunk("doc2", 0, "keep me")]
        embeddings = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        indexer.add_chunks(conn, chunks, embeddings)

        indexer.delete_source(conn, "doc1")

        remaining = conn.execute("SELECT source_path FROM chunks").fetchall()
        assert remaining == [("doc2",)]
        vec_count = conn.execute("SELECT count(*) FROM vec_chunks").fetchone()[0]
        assert vec_count == 1
    finally:
        conn.close()


def test_delete_source_is_a_noop_for_unknown_source(isolated_data_dir):
    conn = indexer.connect()
    try:
        indexer.add_chunks(conn, [_chunk("doc1", 0, "a")], [[1.0, 0.0, 0.0, 0.0]])
        indexer.delete_source(conn, "does-not-exist")
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        assert count == 1
    finally:
        conn.close()


def test_vector_search_returns_closest_first(isolated_data_dir):
    conn = indexer.connect()
    try:
        chunks = [_chunk("doc1", 0, "a"), _chunk("doc1", 1, "b"), _chunk("doc1", 2, "c")]
        embeddings = [[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        indexer.add_chunks(conn, chunks, embeddings)

        results = indexer.vector_search(conn, [1.0, 0.0, 0.0, 0.0], top_k=2)

        assert len(results) == 2
        distances = [distance for _id, distance in results]
        assert distances == sorted(distances)
    finally:
        conn.close()


def test_rebuild_and_load_bm25_roundtrip(isolated_data_dir):
    conn = indexer.connect()
    try:
        chunks = [
            _chunk("doc1", 0, "apple banana"),
            _chunk("doc1", 1, "banana cherry"),
            _chunk("doc2", 0, "date fig"),
        ]
        embeddings = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        indexer.add_chunks(conn, chunks, embeddings)

        indexer.rebuild_bm25(conn)
        bm25, ids = indexer.load_bm25()

        assert bm25 is not None
        assert len(ids) == 3

        scores = bm25.get_scores(["apple"])
        assert scores[0] > 0  # only the first chunk contains "apple"
        assert scores[1] == 0
        assert scores[2] == 0
    finally:
        conn.close()


def test_load_bm25_returns_none_when_index_file_missing(isolated_data_dir):
    bm25, ids = indexer.load_bm25()
    assert bm25 is None
    assert ids == []


def test_rebuild_bm25_with_no_chunks_stores_none(isolated_data_dir):
    conn = indexer.connect()
    try:
        indexer.rebuild_bm25(conn)
        bm25, ids = indexer.load_bm25()
        assert bm25 is None
        assert ids == []
    finally:
        conn.close()
