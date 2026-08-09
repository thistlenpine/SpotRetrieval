import json

import pytest

from ingest.google_export import _extract_file_id

_FAKE_ID = "abcdefghijklmnopqrstuvwx123456"  # 31 chars, well over the 25-char minimum


def test_extract_file_id_from_doc_id(tmp_path):
    stub = tmp_path / "f.gdoc"
    stub.write_text(json.dumps({"doc_id": _FAKE_ID}), encoding="utf-8")
    assert _extract_file_id(stub) == _FAKE_ID


def test_extract_file_id_from_resource_id(tmp_path):
    stub = tmp_path / "f.gsheet"
    stub.write_text(json.dumps({"resource_id": f"spreadsheet:{_FAKE_ID}"}), encoding="utf-8")
    assert _extract_file_id(stub) == _FAKE_ID


def test_extract_file_id_prefers_doc_id_over_resource_id(tmp_path):
    other_id = "z" * 30
    stub = tmp_path / "f.gdoc"
    stub.write_text(json.dumps({"doc_id": _FAKE_ID, "resource_id": other_id}), encoding="utf-8")
    assert _extract_file_id(stub) == _FAKE_ID


def test_extract_file_id_from_url(tmp_path):
    stub = tmp_path / "f.gdoc"
    stub.write_text(
        json.dumps({"url": f"https://docs.google.com/document/d/{_FAKE_ID}/edit"}),
        encoding="utf-8",
    )
    assert _extract_file_id(stub) == _FAKE_ID


def test_extract_file_id_raises_when_no_id_present(tmp_path):
    stub = tmp_path / "f.gdoc"
    stub.write_text(json.dumps({"other": "nothing useful here"}), encoding="utf-8")
    with pytest.raises(ValueError):
        _extract_file_id(stub)


def test_extract_file_id_raises_when_short_id_does_not_match(tmp_path):
    stub = tmp_path / "f.gdoc"
    stub.write_text(json.dumps({"doc_id": "short"}), encoding="utf-8")
    with pytest.raises(ValueError):
        _extract_file_id(stub)
