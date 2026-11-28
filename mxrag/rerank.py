"""Cross-encoder reranking (local, CPU, via fastembed).

The hybrid search (vectors + BM25) is fast but judges query and passage separately.
A cross-encoder reads the query and each candidate passage *together* and scores how
well the passage answers the question – noticeably more precise. It is too slow to run
over the whole index, so it re-orders only the top ~30 candidates (~100–400 ms on CPU).
"""

from __future__ import annotations

import logging
from typing import Protocol

log = logging.getLogger(__name__)

# Cross-encoders read at most ~512 tokens; longer passages are truncated by the model,
# trimming here just avoids tokenising text that would be thrown away.
_MAX_CHARS = 2500


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class FastEmbedReranker:
    def __init__(self, settings):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        settings.models_dir.mkdir(parents=True, exist_ok=True)
        self.model = TextCrossEncoder(model_name=settings.rerank_model, cache_dir=str(settings.models_dir))

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, [p[:_MAX_CHARS] for p in passages], batch_size=32)]


def make_reranker(settings) -> Reranker | None:
    """Return a reranker, or None if disabled or the model can't be loaded (search then
    falls back to the hybrid ranking instead of failing)."""
    if not settings.rerank:
        return None
    try:
        return FastEmbedReranker(settings)
    except Exception as e:
        log.warning("Reranker '%s' unavailable, using hybrid ranking only: %s", settings.rerank_model, e)
        return None
