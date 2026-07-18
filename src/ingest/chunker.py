"""Splits document text into overlapping chunks carrying source metadata."""
from dataclasses import dataclass

from config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS


@dataclass
class Chunk:
    text: str
    source_path: str
    source_label: str  # display name, e.g. file path or Google Doc name
    source_link: str  # local path or web view link
    chunk_index: int


def chunk_document(text: str, source_path: str, source_label: str, source_link: str) -> list[Chunk]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    index = 0
    step = CHUNK_SIZE_CHARS - CHUNK_OVERLAP_CHARS
    while start < len(text):
        piece = text[start : start + CHUNK_SIZE_CHARS]
        chunks.append(
            Chunk(
                text=piece,
                source_path=source_path,
                source_label=source_label,
                source_link=source_link,
                chunk_index=index,
            )
        )
        index += 1
        start += step
    return chunks
