from dataclasses import dataclass

from ingest import indexer, pipeline
from ingest.walker import DriveFile


def _dummy_embed_batch(texts):
    return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def test_run_ingestion_indexes_new_files_then_skips_unchanged_on_rerun(
    isolated_data_dir, monkeypatch, tmp_path
):
    f1 = tmp_path / "a.txt"
    f1.write_text("hello world", encoding="utf-8")
    f2 = tmp_path / "b.txt"
    f2.write_text("goodbye world", encoding="utf-8")

    files = [DriveFile(path=f1, kind="local"), DriveFile(path=f2, kind="local")]
    monkeypatch.setattr(pipeline, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "iter_drive_files", lambda root: iter(files))
    monkeypatch.setattr(pipeline, "embed_batch", _dummy_embed_batch)

    pipeline.run_ingestion()

    state = pipeline._load_state()
    assert str(f1) in state
    assert str(f2) in state

    conn = indexer.connect()
    try:
        rows = conn.execute("SELECT source_label FROM chunks ORDER BY source_label").fetchall()
    finally:
        conn.close()
    assert rows == [("a.txt",), ("b.txt",)]

    # Second run: mtimes are unchanged, so the extractor must not run again.
    extract_calls = []
    monkeypatch.setattr(
        pipeline.extractors,
        "extract_text",
        lambda p: extract_calls.append(p) or "unused",
    )

    pipeline.run_ingestion()

    assert extract_calls == []


def test_run_ingestion_reindexes_files_whose_mtime_changed(
    isolated_data_dir, monkeypatch, tmp_path
):
    f1 = tmp_path / "a.txt"
    f1.write_text("version one", encoding="utf-8")

    monkeypatch.setattr(pipeline, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "embed_batch", _dummy_embed_batch)
    monkeypatch.setattr(
        pipeline, "iter_drive_files", lambda root: iter([DriveFile(path=f1, kind="local")])
    )
    pipeline.run_ingestion()

    # Bump the mtime and change the content, simulating an edited file.
    f1.write_text("version two, much longer than before", encoding="utf-8")
    import os

    os.utime(f1, (f1.stat().st_atime, f1.stat().st_mtime + 5))

    pipeline.run_ingestion()

    conn = indexer.connect()
    try:
        rows = conn.execute("SELECT text FROM chunks").fetchall()
    finally:
        conn.close()
    assert rows == [("version two, much longer than before",)]


def test_run_ingestion_removes_stale_sources_no_longer_seen(
    isolated_data_dir, monkeypatch, tmp_path
):
    f1 = tmp_path / "a.txt"
    f1.write_text("hello world", encoding="utf-8")

    monkeypatch.setattr(pipeline, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "embed_batch", _dummy_embed_batch)
    monkeypatch.setattr(
        pipeline, "iter_drive_files", lambda root: iter([DriveFile(path=f1, kind="local")])
    )
    pipeline.run_ingestion()

    # File is gone from the next walk (deleted, moved, or excluded).
    monkeypatch.setattr(pipeline, "iter_drive_files", lambda root: iter([]))
    pipeline.run_ingestion()

    assert pipeline._load_state() == {}

    conn = indexer.connect()
    try:
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()
    assert count == 0


def test_run_ingestion_skips_file_that_fails_extraction(isolated_data_dir, monkeypatch, tmp_path):
    f1 = tmp_path / "broken.txt"
    f1.write_text("irrelevant", encoding="utf-8")

    def raising_extract(path):
        raise ValueError("boom")

    monkeypatch.setattr(pipeline, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "embed_batch", _dummy_embed_batch)
    monkeypatch.setattr(pipeline.extractors, "extract_text", raising_extract)
    monkeypatch.setattr(
        pipeline, "iter_drive_files", lambda root: iter([DriveFile(path=f1, kind="local")])
    )

    pipeline.run_ingestion()

    assert pipeline._load_state() == {}
    conn = indexer.connect()
    try:
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()
    assert count == 0


def test_run_ingestion_handles_google_stub_files_and_reuses_exporter(
    isolated_data_dir, monkeypatch, tmp_path
):
    stub1 = tmp_path / "doc1.gdoc"
    stub1.write_text("{}", encoding="utf-8")
    stub2 = tmp_path / "doc2.gdoc"
    stub2.write_text("{}", encoding="utf-8")

    @dataclass
    class FakeDoc:
        text: str
        modified_time: str
        name: str
        web_view_link: str

    class FakeExporter:
        instances = 0

        def __init__(self):
            FakeExporter.instances += 1

        def export(self, path):
            return FakeDoc(
                text=f"content of {path.name}",
                modified_time="2024-01-01T00:00:00Z",
                name=path.stem,
                web_view_link=f"https://example.com/{path.name}",
            )

    monkeypatch.setattr(pipeline, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "GoogleExporter", FakeExporter)
    monkeypatch.setattr(pipeline, "embed_batch", _dummy_embed_batch)
    monkeypatch.setattr(
        pipeline,
        "iter_drive_files",
        lambda root: iter(
            [DriveFile(path=stub1, kind="google_stub"), DriveFile(path=stub2, kind="google_stub")]
        ),
    )

    pipeline.run_ingestion()

    assert FakeExporter.instances == 1  # lazily created once, reused across stubs

    conn = indexer.connect()
    try:
        rows = conn.execute("SELECT source_label, text FROM chunks ORDER BY source_label").fetchall()
    finally:
        conn.close()
    assert rows == [
        ("./doc1", "content of doc1.gdoc"),
        ("./doc2", "content of doc2.gdoc"),
    ]
