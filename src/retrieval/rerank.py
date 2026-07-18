"""Reranks candidate chunks by relevance using a Claude API prompted rerank."""
import json

from anthropic import Anthropic

from config import ANTHROPIC_API_KEY, RERANK_MODEL

_client = Anthropic(api_key=ANTHROPIC_API_KEY)

_PROMPT = """You are ranking document snippets by relevance to a search query.

Query: {query}

Snippets:
{snippets}

Return a JSON array of the snippet ids, ordered from most to least relevant \
to the query. Only include ids that are at least somewhat relevant; omit \
clearly irrelevant ones. Respond with ONLY the JSON array, no other text."""


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    if not candidates:
        return []

    snippet_blocks = "\n\n".join(
        f"[id={c['id']}] {c['text'][:800]}" for c in candidates
    )
    prompt = _PROMPT.format(query=query, snippets=snippet_blocks)

    response = _client.messages.create(
        model=RERANK_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()

    try:
        ranked_ids = json.loads(raw)
    except json.JSONDecodeError:
        ranked_ids = [c["id"] for c in candidates]

    by_id = {c["id"]: c for c in candidates}
    ranked = [by_id[i] for i in ranked_ids if i in by_id]
    for c in candidates:
        if c["id"] not in {r["id"] for r in ranked}:
            ranked.append(c)
    return ranked[:top_k]
