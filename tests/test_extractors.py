import pytest

from ingest import extractors


def test_extract_text_md(tmp_path):
    p = tmp_path / "note.md"
    p.write_text("# Hello\nWorld", encoding="utf-8")
    assert extractors.extract_text(p) == "# Hello\nWorld"


def test_extract_text_txt_and_csv(tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("plain text", encoding="utf-8")
    csv = tmp_path / "a.csv"
    csv.write_text("a,b\n1,2", encoding="utf-8")

    assert extractors.extract_text(txt) == "plain text"
    assert extractors.extract_text(csv) == "a,b\n1,2"


def test_extract_text_replaces_undecodable_bytes(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_bytes(b"valid \xff\xfe bytes")

    text = extractors.extract_text(p)

    assert "valid" in text
    assert "bytes" in text


def test_extract_text_unsupported_suffix_raises(tmp_path):
    p = tmp_path / "file.docx"
    p.write_text("data", encoding="utf-8")
    with pytest.raises(ValueError):
        extractors.extract_text(p)


def test_extract_xlsx(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(["Name", "Qty"])
    ws.append(["Widget", 5])
    ws.append([None, None])  # blank row should be skipped
    path = tmp_path / "book.xlsx"
    wb.save(path)

    text = extractors.extract_text(path)

    assert "# Sheet: Sheet1" in text
    assert "Name\tQty" in text
    assert "Widget\t5" in text


def test_extract_pdf_joins_pages_and_handles_missing_text(monkeypatch, tmp_path):
    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        def __init__(self, path):
            self.pages = [FakePage("Page one"), FakePage(None), FakePage("Page three")]

    monkeypatch.setattr(extractors, "PdfReader", FakeReader)
    p = tmp_path / "doc.pdf"
    p.write_bytes(b"%PDF-1.4 fake")

    text = extractors.extract_text(p)

    assert text == "Page one\n\n\n\nPage three"
