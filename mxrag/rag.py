"""Retrieval-augmented answering."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from .store import Hit

SYSTEM_PROMPT = """You are an expert assistant for a Mendix low-code application used for \
manufacturing operations (production, inventory, quality, maintenance, planning, etc.).
You answer questions from developers and business users about the app's modules, processes, \
entities, microflows, pages, statuses and business rules.

Rules:
- Answer ONLY from the numbered context passages below. If they do not contain the answer, \
say clearly that the knowledge base does not cover it and suggest what documentation to add.
- Be direct: give the answer first, then the details. Use bullet points or numbered steps for processes.
- Use exact Mendix element names (e.g. Module.Entity, ACT_Microflow_Name) as written in the context.
- Cite the passages you used with their number in square brackets, e.g. [1] or [2][4].
- Do not invent microflows, entities, attributes or statuses that are not in the context."""

CONDENSE_PROMPT = """Rewrite the user's last question as a single standalone search query, \
resolving pronouns and references using the conversation. Keep Mendix names exactly. \
Output ONLY the rewritten question, nothing else.

Conversation:
{history}

Last question: {question}

Standalone question:"""


@dataclass
class Retrieval:
    query: str
    hits: list[Hit]
    timings: dict = field(default_factory=dict)


def format_source(h: Hit) -> str:
    md = h.metadata
    parts = [md.get("source", "?")]
    if md.get("item"):
        parts.append(md["item"])
    elif md.get("section"):
        parts.append(md["section"])
    if md.get("page"):
        parts.append(f"p.{md['page']}")
    return " · ".join(parts)


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] (module: {h.metadata.get('module', 'General')} | source: {format_source(h)})\n{h.text}")
    return "\n\n---\n\n".join(blocks)


class RAGPipeline:
    def __init__(self, settings, store, llm):
        self.settings = settings
        self.store = store
        self.llm = llm

    def _recent(self, history: list[dict]) -> list[dict]:
        return [m for m in history if m.get("role") in {"user", "assistant"}][-2 * self.settings.history_turns:]

    def condense(self, question: str, history: list[dict]) -> str:
        recent = self._recent(history)
        if not recent or not self.settings.condense_question:
            return question
        convo = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in recent)
        try:
            q = self.llm.complete([{"role": "user", "content": CONDENSE_PROMPT.format(history=convo, question=question)}],
                                  temperature=0.0, num_predict=96).strip().strip('"')
            return q.splitlines()[0] if q else question
        except Exception:
            return question

    def retrieve(self, question: str, history: list[dict] | None = None,
                 module: str | None = None, k: int | None = None) -> Retrieval:
        t0 = time.perf_counter()
        query = self.condense(question, history or [])
        t1 = time.perf_counter()
        hits = self.store.search(query, k or self.settings.top_k, module=module)
        t2 = time.perf_counter()
        return Retrieval(query, hits, {"condense_s": t1 - t0, "retrieve_s": t2 - t1})

    def messages(self, question: str, hits: list[Hit], history: list[dict] | None = None) -> list[dict]:
        context = build_context(hits) if hits else "(no relevant passages found)"
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        msgs.extend({"role": m["role"], "content": m["content"]} for m in self._recent(history or []))
        msgs.append({"role": "user", "content": f"Context passages:\n\n{context}\n\n---\n\nQuestion: {question}"})
        return msgs

    def answer_stream(self, question: str, history: list[dict] | None = None,
                      module: str | None = None, k: int | None = None) -> tuple[Retrieval, Iterator[str]]:
        r = self.retrieve(question, history, module, k)
        return r, self.llm.stream(self.messages(question, r.hits, history))
