"""Builds a cited prompt from retrieved chunks and calls Claude for the answer."""
from anthropic import Anthropic

from config import ANTHROPIC_API_KEY, GENERATION_MODEL
from retrieval.retriever import retrieve

_client = Anthropic(api_key=ANTHROPIC_API_KEY)

_SYSTEM_PROMPT = """You answer questions using only the provided document snippets \
from the user's business files. Cite the source label after each claim like \
[source: <label>]. If the snippets don't contain the answer, say so plainly \
instead of guessing."""


def answer_question(query: str) -> dict:
    chunks = retrieve(query)

    if not chunks:
        return {
            "answer": "I couldn't find anything relevant in the indexed documents.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[source: {c['source_label']}]\n{c['text']}" for c in chunks
    )
    prompt = f"Snippets:\n\n{context}\n\nQuestion: {query}"

    response = _client.messages.create(
        model=GENERATION_MODEL,
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )

    sources = [
        {"label": c["source_label"], "link": c["source_link"]}
        for c in chunks
    ]
    # de-duplicate while preserving order
    seen = set()
    unique_sources = []
    for s in sources:
        if s["label"] not in seen:
            seen.add(s["label"])
            unique_sources.append(s)

    return {"answer": response.content[0].text, "sources": unique_sources}
