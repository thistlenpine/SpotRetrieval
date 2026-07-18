"""Incremental ingestion: walk -> extract/export -> chunk -> embed -> index."""
import json
import logging

from config import DRIVE_ROOT, INGESTION_STATE_PATH
from ingest import extractors, indexer
from ingest.chunker import chunk_document
from ingest.embedder import embed_batch
from ingest.google_export import GoogleExporter
from ingest.walker import iter_drive_files

logger = logging.getLogger(__name__)


def _load_state() -> dict:
    if INGESTION_STATE_PATH.exists():
        return json.loads(INGESTION_STATE_PATH.read_text(encoding="utf-8"))
    return {}


def _save_state(state: dict) -> None:
    INGESTION_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    INGESTION_STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_ingestion() -> None:
    conn = indexer.connect()
    state = _load_state()
    seen_keys = set()
    exporter = None  # lazily created only if a google stub is encountered

    for drive_file in iter_drive_files(DRIVE_ROOT):
        source_key = str(drive_file.path)
        seen_keys.add(source_key)

        if drive_file.kind == "local":
            fingerprint = str(drive_file.path.stat().st_mtime_ns)
            if state.get(source_key) == fingerprint:
                continue
            try:
                text = extractors.extract_text(drive_file.path)
            except Exception:
                logger.exception("Failed to extract %s, skipping", drive_file.path)
                continue
            source_label = str(drive_file.path.relative_to(DRIVE_ROOT))
            source_link = str(drive_file.path)

        else:  # google_stub
            if exporter is None:
                exporter = GoogleExporter()
            try:
                doc = exporter.export(drive_file.path)
            except Exception:
                logger.exception("Failed to export %s, skipping", drive_file.path)
                continue
            fingerprint = doc.modified_time
            if state.get(source_key) == fingerprint:
                continue
            text = doc.text
            source_label = f"{drive_file.path.relative_to(DRIVE_ROOT).parent}/{doc.name}"
            source_link = doc.web_view_link

        indexer.delete_source(conn, source_key)
        chunks = chunk_document(text, source_key, source_label, source_link)
        if chunks:
            embeddings = embed_batch([c.text for c in chunks])
            indexer.add_chunks(conn, chunks, embeddings)
        state[source_key] = fingerprint
        logger.info("Indexed %s (%d chunks)", source_label, len(chunks))

    # Remove files that were indexed before but no longer exist / are no longer ingestible
    stale_keys = set(state.keys()) - seen_keys
    for stale_key in stale_keys:
        indexer.delete_source(conn, stale_key)
        del state[stale_key]
        logger.info("Removed stale source: %s", stale_key)

    indexer.rebuild_bm25(conn)
    _save_state(state)
    conn.close()
    logger.info(
        "Ingestion complete. %d sources tracked, %d removed.", len(state), len(stale_keys)
    )
