from ingest.walker import iter_drive_files


def _touch(path, content=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_iter_drive_files_yields_supported_local_and_stub_files(tmp_path):
    _touch(tmp_path / "a.txt")
    _touch(tmp_path / "b.pdf")
    _touch(tmp_path / "c.gdoc")
    _touch(tmp_path / "ignored.docx")
    _touch(tmp_path / "sub" / "d.md")

    results = {(f.path, f.kind) for f in iter_drive_files(tmp_path)}

    assert (tmp_path / "a.txt", "local") in results
    assert (tmp_path / "b.pdf", "local") in results
    assert (tmp_path / "c.gdoc", "google_stub") in results
    assert (tmp_path / "sub" / "d.md", "local") in results
    assert not any(path.name == "ignored.docx" for path, _kind in results)
    assert len(results) == 4


def test_iter_drive_files_excludes_private_dir_at_any_depth(tmp_path):
    _touch(tmp_path / "999_Private" / "secret.txt")
    _touch(tmp_path / "nested" / "999_Private" / "deep_secret.md")
    _touch(tmp_path / "visible.txt")

    results = list(iter_drive_files(tmp_path))
    paths = {f.path for f in results}

    assert tmp_path / "visible.txt" in paths
    assert not any("999_Private" in f.path.parts for f in results)
    assert len(results) == 1


def test_iter_drive_files_ignores_unsupported_extensions(tmp_path):
    _touch(tmp_path / "notes.docx")
    _touch(tmp_path / "image.png")
    _touch(tmp_path / "keep.csv")

    results = list(iter_drive_files(tmp_path))

    assert [f.path.name for f in results] == ["keep.csv"]
