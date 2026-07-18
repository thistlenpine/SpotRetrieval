"""Extracts plain text from locally-readable files."""
from pathlib import Path

import openpyxl
from pypdf import PdfReader


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix in (".xlsx", ".xls"):
        return _extract_xlsx(path)
    if suffix in (".md", ".txt", ".csv"):
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"No extractor registered for {path}")


def _extract_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _extract_xlsx(path: Path) -> str:
    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    parts = []
    for sheet in workbook.worksheets:
        rows = []
        for row in sheet.iter_rows(values_only=True):
            cells = ["" if v is None else str(v) for v in row]
            if any(cells):
                rows.append("\t".join(cells))
        parts.append(f"# Sheet: {sheet.title}\n" + "\n".join(rows))
    return "\n\n".join(parts)
