from retrieval import rerank as rerank_module


class FakeContent:
    def __init__(self, text):
        self.text = text


class FakeResponse:
    def __init__(self, text):
        self.content = [FakeContent(text)]


def test_rerank_empty_candidates_short_circuits_without_calling_api(monkeypatch):
    called = False

    def fake_create(**kwargs):
        nonlocal called
        called = True
        return FakeResponse("[]")

    monkeypatch.setattr(rerank_module._client.messages, "create", fake_create)

    result = rerank_module.rerank("q", [], top_k=5)

    assert result == []
    assert called is False


def test_rerank_orders_by_returned_ids_and_appends_unmentioned(monkeypatch):
    candidates = [
        {"id": 1, "text": "alpha"},
        {"id": 2, "text": "beta"},
        {"id": 3, "text": "gamma"},
    ]
    monkeypatch.setattr(rerank_module._client.messages, "create", lambda **kw: FakeResponse("[3, 1]"))

    result = rerank_module.rerank("q", candidates, top_k=5)

    assert [c["id"] for c in result] == [3, 1, 2]


def test_rerank_falls_back_to_original_order_on_invalid_json(monkeypatch):
    candidates = [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]
    monkeypatch.setattr(rerank_module._client.messages, "create", lambda **kw: FakeResponse("not json"))

    result = rerank_module.rerank("q", candidates, top_k=5)

    assert [c["id"] for c in result] == [1, 2]


def test_rerank_ignores_unknown_ids_from_the_model(monkeypatch):
    candidates = [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]
    monkeypatch.setattr(rerank_module._client.messages, "create", lambda **kw: FakeResponse("[99, 2]"))

    result = rerank_module.rerank("q", candidates, top_k=5)

    assert [c["id"] for c in result] == [2, 1]


def test_rerank_respects_top_k_truncation(monkeypatch):
    candidates = [{"id": i, "text": str(i)} for i in range(5)]
    monkeypatch.setattr(
        rerank_module._client.messages, "create", lambda **kw: FakeResponse("[0,1,2,3,4]")
    )

    result = rerank_module.rerank("q", candidates, top_k=2)

    assert [c["id"] for c in result] == [0, 1]


def test_rerank_prompt_includes_query_and_snippets(monkeypatch):
    candidates = [{"id": 1, "text": "some snippet text"}]
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return FakeResponse("[1]")

    monkeypatch.setattr(rerank_module._client.messages, "create", fake_create)

    rerank_module.rerank("my query", candidates, top_k=5)

    prompt = captured["messages"][0]["content"]
    assert "my query" in prompt
    assert "some snippet text" in prompt
    assert "[id=1]" in prompt
