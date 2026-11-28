"""Local hybrid index: ChromaDB (on-disk HNSW vectors) + in-memory BM25 keywords.

Why hybrid? Mendix apps are full of exact identifiers – `ACT_ProductionOrder_Release`,
`Inventory.StockMovement`, `ENUM_OrderStatus`. Semantic vectors are great for
"how does a work order get released?", keyword search is great for exact names.
Results from both are fused with Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings as ChromaSettings

from .loaders import Document

_RRF_K = 60


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; identifiers are also split on '_', '.' and camelCase,
    so `ACT_ProductionOrder_Release` matches 'production order release' too."""
    tokens: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9_.$]+", text):
        raw = raw.strip("._$")
        if not raw:
            continue
        low = raw.lower()
        tokens.append(low)
        parts = [p for p in re.split(r"[_.$]+", raw) if p]
        sub: list[str] = []
        for p in parts:
            sub.extend(re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", p))
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
        if len(sub) > 1:
            tokens.extend(s.lower() for s in sub)
    return tokens


def _clean_meta(md: dict) -> dict:
    out = {}
    for k, v in md.items():
        if v is None or k == "id":
            continue
        out[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out


class HybridStore:
    def __init__(self, settings, embedder, reranker=None):
        self.settings = settings
        self.embedder = embedder
        self.reranker = reranker  # optional cross-encoder, see rerank.py
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False))
        self.col = self.client.get_or_create_collection(
            settings.collection, metadata={"hnsw:space": "cosine"}, embedding_function=None)
        self._lock = threading.Lock()
        self._bm25 = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: list[str] = []
        self._bm25_meta: list[dict] = []
        self._item_index: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ writes
    def add(self, chunks: list[Document], batch: int = 256) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            texts = [c.text for c in part]
            self.col.upsert(
                ids=[c.metadata["id"] for c in part],
                embeddings=self.embedder.embed_documents(texts),
                documents=texts,
                metadatas=[_clean_meta(c.metadata) for c in part],
            )
        self.invalidate()

    def delete_source(self, source: str) -> None:
        self.col.delete(where={"source": source})
        self.invalidate()

    def reset(self) -> None:
        self.client.delete_collection(self.settings.collection)
        self.col = self.client.get_or_create_collection(
            self.settings.collection, metadata={"hnsw:space": "cosine"}, embedding_function=None)
        self.invalidate()

    def invalidate(self) -> None:
        with self._lock:
            self._bm25 = None

    # ------------------------------------------------------------------ reads
    def count(self) -> int:
        return self.col.count()

    def _ensure_bm25(self) -> None:
        with self._lock:
            if self._bm25 is not None:
                return
            from rank_bm25 import BM25Okapi

            data = self.col.get(include=["documents", "metadatas"])
            self._bm25_ids = data["ids"]
            self._bm25_docs = data["documents"] or []
            self._bm25_meta = data["metadatas"] or []
            self._item_index = {}
            for i, md in enumerate(self._bm25_meta):
                item = str(md.get("item") or "").lower()
                if item:
                    self._item_index.setdefault(item, []).append(i)
                    if "." in item:
                        self._item_index.setdefault(item.split(".", 1)[1], []).append(i)
            corpus = [tokenize(d) for d in self._bm25_docs]
            self._bm25 = BM25Okapi(corpus) if corpus else False

    def modules(self) -> list[str]:
        self._ensure_bm25()
        return sorted({m.get("module", "General") for m in self._bm25_meta})

    def warmup(self) -> None:
        self._ensure_bm25()

    def records(self) -> list[tuple[str, str, dict]]:
        """All indexed chunks as (id, text, metadata) – served from the in-memory cache."""
        self._ensure_bm25()
        return list(zip(self._bm25_ids, self._bm25_docs, self._bm25_meta))

    def _vector_search(self, query: str, n: int, module: str | None) -> list[tuple[str, str, dict]]:
        if self.count() == 0:
            return []
        res = self.col.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(n, self.count()),
            where={"module": module} if module else None,
            include=["documents", "metadatas"],
        )
        return list(zip(res["ids"][0], res["documents"][0], res["metadatas"][0]))

    def _keyword_search(self, query: str, n: int, module: str | None) -> list[tuple[str, str, dict]]:
        self._ensure_bm25()
        if not self._bm25:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if module and self._bm25_meta[i].get("module") != module:
                continue
            out.append((self._bm25_ids[i], self._bm25_docs[i], self._bm25_meta[i]))
            if len(out) >= n:
                break
        return out

    def _exact_items(self, query: str, module: str | None) -> list[tuple[str, str, dict]]:
        """Chunks of model elements (from .mpr) whose name appears verbatim in the query."""
        self._ensure_bm25()
        out = []
        for word in re.findall(r"[A-Za-z0-9_.]+", query):
            for i in self._item_index.get(word.strip(".").lower(), []):
                if not module or self._bm25_meta[i].get("module") == module:
                    out.append((self._bm25_ids[i], self._bm25_docs[i], self._bm25_meta[i]))
        return out

    def search(self, query: str, k: int = 6, module: str | None = None, rerank: bool = True) -> list[Hit]:
        pool = max(k * 4, 20, self.settings.rerank_candidates if self.reranker and rerank else 0)
        hits: dict[str, Hit] = {}
        # An exact element-name match is the strongest possible signal: pin it on top.
        for cid, doc, md in self._exact_items(query, module):
            hits.setdefault(cid, Hit(cid, doc, md, 0.0))
            hits[cid].score += 1.0
        for rank, (cid, doc, md) in enumerate(self._vector_search(query, pool, module)):
            s = 1.0 / (_RRF_K + rank + 1)
            if cid in hits:
                hits[cid].score += s
                hits[cid].vector_rank = rank + 1
            else:
                hits[cid] = Hit(cid, doc, md, s, vector_rank=rank + 1)
        w = self.settings.bm25_weight
        if w > 0:
            for rank, (cid, doc, md) in enumerate(self._keyword_search(query, pool, module)):
                s = w / (_RRF_K + rank + 1)
                if cid in hits:
                    hits[cid].score += s
                    hits[cid].keyword_rank = rank + 1
                else:
                    hits[cid] = Hit(cid, doc, md, s, keyword_rank=rank + 1)
        fused = sorted(hits.values(), key=lambda h: h.score, reverse=True)
        if not (rerank and self.reranker) or len(fused) <= 1:
            return fused[:k]
        return self._rerank(query, fused, k)

    def _rerank(self, query: str, fused: list[Hit], k: int) -> list[Hit]:
        """Re-order the top candidates with the cross-encoder. Exact element-name matches
        stay pinned on top – the user asked about that element by name."""
        pinned = [h for h in fused if h.score >= 1.0]
        cands = [h for h in fused if h.score < 1.0][: self.settings.rerank_candidates]
        if not cands:
            return pinned[:k]
        try:
            scores = self.reranker.score(query, [h.text for h in cands])
        except Exception as e:  # never let reranking break search
            import logging

            logging.getLogger(__name__).warning("Reranking failed, using hybrid order: %s", e)
            return fused[:k]
        for h, sc in zip(cands, scores):
            h.rerank_score = sc
        cands.sort(key=lambda h: h.rerank_score, reverse=True)
        return (pinned + cands)[:k]
