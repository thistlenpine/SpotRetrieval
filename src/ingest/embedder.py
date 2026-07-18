"""Local embeddings via a running Ollama server (no Python ML deps)."""
import requests

from config import EMBEDDING_MODEL, OLLAMA_BASE_URL


def embed(text: str) -> list[float]:
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBEDDING_MODEL, "prompt": text},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    if "embedding" not in data:
        raise RuntimeError(
            f"Ollama did not return an embedding (is '{EMBEDDING_MODEL}' pulled?): {data}"
        )
    return data["embedding"]


def embed_batch(texts: list[str]) -> list[list[float]]:
    return [embed(t) for t in texts]
