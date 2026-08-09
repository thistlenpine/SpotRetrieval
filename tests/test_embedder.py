import pytest
import requests

from ingest import embedder


class FakeResponse:
    def __init__(self, json_data, status_ok=True):
        self._json = json_data
        self._status_ok = status_ok

    def raise_for_status(self):
        if not self._status_ok:
            raise requests.HTTPError("boom")

    def json(self):
        return self._json


def test_embed_posts_to_ollama_and_returns_embedding(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse({"embedding": [0.1, 0.2, 0.3]})

    monkeypatch.setattr(embedder.requests, "post", fake_post)

    result = embedder.embed("hello")

    assert result == [0.1, 0.2, 0.3]
    assert captured["url"].endswith("/api/embeddings")
    assert captured["json"]["prompt"] == "hello"
    assert captured["timeout"] == 60


def test_embed_raises_when_response_has_no_embedding_key(monkeypatch):
    monkeypatch.setattr(
        embedder.requests, "post", lambda *a, **k: FakeResponse({"error": "model not found"})
    )
    with pytest.raises(RuntimeError):
        embedder.embed("hello")


def test_embed_raises_on_http_error(monkeypatch):
    monkeypatch.setattr(
        embedder.requests, "post", lambda *a, **k: FakeResponse({}, status_ok=False)
    )
    with pytest.raises(requests.HTTPError):
        embedder.embed("hello")


def test_embed_batch_calls_embed_for_each_text(monkeypatch):
    calls = []

    def fake_embed(text):
        calls.append(text)
        return [len(text)]

    monkeypatch.setattr(embedder, "embed", fake_embed)

    result = embedder.embed_batch(["a", "bb", "ccc"])

    assert result == [[1], [2], [3]]
    assert calls == ["a", "bb", "ccc"]


def test_embed_batch_empty_list():
    assert embedder.embed_batch([]) == []
