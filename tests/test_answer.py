from generation import answer as answer_module


class FakeContent:
    def __init__(self, text):
        self.text = text


class FakeResponse:
    def __init__(self, text):
        self.content = [FakeContent(text)]


def test_answer_question_returns_placeholder_when_no_chunks(monkeypatch):
    monkeypatch.setattr(answer_module, "retrieve", lambda query: [])
    called = False

    def fake_create(**kwargs):
        nonlocal called
        called = True
        return FakeResponse("should not happen")

    monkeypatch.setattr(answer_module._client.messages, "create", fake_create)

    result = answer_module.answer_question("anything")

    assert result == {
        "answer": "I couldn't find anything relevant in the indexed documents.",
        "sources": [],
    }
    assert called is False


def test_answer_question_builds_prompt_and_dedupes_sources(monkeypatch):
    chunks = [
        {"source_label": "doc-a", "source_link": "link-a", "text": "chunk1"},
        {"source_label": "doc-a", "source_link": "link-a", "text": "chunk2"},
        {"source_label": "doc-b", "source_link": "link-b", "text": "chunk3"},
    ]
    monkeypatch.setattr(answer_module, "retrieve", lambda query: chunks)

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return FakeResponse("Here is the answer [source: doc-a]")

    monkeypatch.setattr(answer_module._client.messages, "create", fake_create)

    result = answer_module.answer_question("what happened?")

    assert result["answer"] == "Here is the answer [source: doc-a]"
    assert result["sources"] == [
        {"label": "doc-a", "link": "link-a"},
        {"label": "doc-b", "link": "link-b"},
    ]

    prompt = captured["messages"][0]["content"]
    assert "chunk1" in prompt
    assert "chunk3" in prompt
    assert "what happened?" in prompt
    assert captured["system"] == answer_module._SYSTEM_PROMPT
