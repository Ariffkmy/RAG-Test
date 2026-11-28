"""Embedding back-ends. Default: a local Ollama embedding model."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import requests


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    def __init__(self, settings):
        self.url = f"{settings.ollama_url}/api/embed"
        self.model = settings.embed_model
        self.doc_prefix = settings.embed_doc_prefix
        self.query_prefix = settings.embed_query_prefix
        self.batch = max(1, settings.embed_batch_size)
        self.keep_alive = settings.keep_alive
        self._session = requests.Session()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            r = self._session.post(self.url, json={
                "model": self.model, "input": texts[i:i + self.batch],
                "keep_alive": self.keep_alive, "truncate": True,
            }, timeout=300)
            if r.status_code == 404:
                raise RuntimeError(f"Embedding model '{self.model}' not found. Run: ollama pull {self.model}")
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


class HashEmbedder:
    """Dependency-free bag-of-words hashing embedder. Only for tests / smoke checks –
    it has no semantic understanding."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def make_embedder(settings) -> Embedder:
    if settings.embed_model == "hash":
        return HashEmbedder()
    return OllamaEmbedder(settings)
