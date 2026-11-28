"""MCP server: lets the Claude desktop app / Claude Code search your local Mendix index.

Claude (on your subscription) does the reasoning and writing; this server only runs
the local hybrid search and returns passages. Your knowledge folder, the vector index
and the embedding model never leave your laptop – only the passages Claude asks
for in a conversation are sent to it.

Run directly:   python -m mxrag mcp        (stdio transport – Claude starts it for you)
Print config:   python -m mxrag mcp-config
"""

from __future__ import annotations

import difflib
import logging
import sys
import threading
from collections import Counter, defaultdict

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
from mcp.types import ToolAnnotations

from .config import load_settings
from .rag import format_source

# stdout is the MCP channel – all logging must go to stderr.
logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="mxrag: %(levelname)s %(message)s")
log = logging.getLogger("mxrag.mcp")

INSTRUCTIONS = """\
This server gives you read access to the local knowledge base of the user's Mendix \
application (a manufacturing app with many modules and processes). It contains \
extracted model elements from the Mendix project (.mpr: entities, associations, \
microflows/nanoflows with their steps, pages, enumerations, scheduled events, module \
overviews) and the team's own documentation (processes, SOPs, specs).

How to use it:
- For any question about the app, call `search_mendix_knowledge` first, and answer \
from what it returns. Search again with different wording or exact element names \
(e.g. ACT_WorkOrder_Release, Production.WorkOrder) if the first results are thin.
- Use `get_element` to read the full definition of an entity, microflow, page or \
document once you know its name; use `list_elements` to enumerate a module's \
contents and `list_modules` for an overview.
- Quote exact Mendix names, cite the source shown for each passage, and say clearly \
when the knowledge base does not contain the answer instead of guessing.
"""

mcp = _Server("mendix-knowledge", instructions=INSTRUCTIONS)
_READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

# ----------------------------------------------------------------------------- lazy state

_state: dict = {}
_init_lock = threading.Lock()


def _store():
    """Create the embedder + store on first use (keeps server start-up instant)."""
    with _init_lock:
        if "store" not in _state:
            from .embeddings import make_embedder
            from .rerank import make_reranker
            from .store import HybridStore

            settings = load_settings()
            _state["settings"] = settings
            _state["store"] = HybridStore(settings, make_embedder(settings), make_reranker(settings))
            _state["store"].warmup()
        return _state["store"]


def _warm_in_background():
    def run():
        try:
            _store()
        except Exception as e:  # reported again on first tool call
            log.warning("warm-up failed: %s", e)

    threading.Thread(target=run, daemon=True).start()


def _empty_hint() -> str:
    s = _state.get("settings") or load_settings()
    return (f"The knowledge base is empty. Ask the user to put their Mendix docs or .mpr file in "
            f"{s.knowledge_dir} and then call `reindex_knowledge` (or run `python -m mxrag ingest`).")


def _strip_header(text: str) -> str:
    """Drop the '[Module: X] Title > Section' breadcrumb line added at chunking time."""
    return text.split("\n", 1)[1] if text.startswith("[Module:") and "\n" in text else text


# ----------------------------------------------------------------------------- tools


@mcp.tool(annotations=_READ_ONLY)
def search_mendix_knowledge(query: str, module: str | None = None, top_k: int = 8) -> str:
    """Search the local Mendix application knowledge base (hybrid semantic + keyword search).

    Args:
        query: Natural-language question or exact Mendix element names, e.g.
            "how is a work order released" or "ACT_WorkOrder_Release".
        module: Optional Mendix module name to restrict the search (see list_modules).
        top_k: Number of passages to return (1-20).
    """
    store = _store()
    if store.count() == 0:
        return _empty_hint()
    hits = store.search(query, max(1, min(int(top_k), 20)), module=module or None)
    if not hits:
        return f"No passages found for {query!r}" + (f" in module {module}." if module else ".")
    out = []
    for i, h in enumerate(hits, 1):
        md = h.metadata
        kind = md.get("doc_type", "")
        out.append(f"[{i}] module: {md.get('module', 'General')} | type: {kind} | source: {format_source(h)}\n"
                   f"{h.text}")
    return "\n\n---\n\n".join(out)


@mcp.tool(annotations=_READ_ONLY)
def get_element(name: str) -> str:
    """Return the full text of one Mendix element or document.

    Args:
        name: A qualified element name ("Production.ACT_WorkOrder_Release",
            "Inventory.StockItem"), a bare element name ("ACT_WorkOrder_Release"),
            or a knowledge-file path as shown in search results ("Production/work_orders.md").
    """
    store = _store()
    records = store.records()
    if not records:
        return _empty_hint()
    key = name.strip().strip("`").lower()

    def matches(md: dict) -> bool:
        item = str(md.get("item", "")).lower()
        return bool(item) and (item == key or item.split(".", 1)[-1] == key)

    chosen = [r for r in records if matches(r[2])]
    if not chosen:
        chosen = [r for r in records if str(r[2].get("source", "")).lower() == key]
    if not chosen:
        names = sorted({str(md.get("item")) for _, _, md in records if md.get("item")}
                       | {str(md.get("source")) for _, _, md in records})
        close = difflib.get_close_matches(name, names, n=8, cutoff=0.5)
        hint = ("Did you mean: " + ", ".join(close)) if close else "Try search_mendix_knowledge instead."
        return f"No element or document named {name!r}. {hint}"

    groups: dict[tuple, list] = defaultdict(list)
    for _, text, md in chosen:
        groups[(md.get("source"), md.get("item"), md.get("page"))].append(
            (int(md.get("chunk", 0)), text, str(md.get("section", ""))))
    parts = []
    for (source, item, page), chunks in groups.items():
        chunks.sort()
        label = " · ".join(str(x) for x in (source, item, f"p.{page}" if page else None) if x)
        pieces, prev = [], None
        for _, text, section in chunks:
            if section and section != prev:
                pieces.append(f"### {section}")
            prev = section
            pieces.append(_strip_header(text))
        body = "\n\n".join(pieces)
        parts.append(f"## {label}\n\n{body}")
    return "\n\n".join(parts)


@mcp.tool(annotations=_READ_ONLY)
def list_modules() -> str:
    """List the Mendix modules in the knowledge base with counts of what each contains."""
    store = _store()
    records = store.records()
    if not records:
        return _empty_hint()
    per_module: dict[str, Counter] = defaultdict(Counter)
    seen = set()
    for _, _, md in records:
        key = (md.get("module"), md.get("source"), md.get("item"))
        if key in seen:  # count elements/documents, not chunks
            continue
        seen.add(key)
        per_module[md.get("module", "General")][md.get("doc_type", "document")] += 1
    lines = []
    for module in sorted(per_module):
        counts = ", ".join(f"{n} {t}" for t, n in per_module[module].most_common())
        lines.append(f"- {module}: {counts}")
    return f"{len(per_module)} modules, {len(records)} indexed passages:\n" + "\n".join(lines)


@mcp.tool(annotations=_READ_ONLY)
def list_elements(module: str, element_type: str | None = None) -> str:
    """List element names (from the .mpr) and documents in one module.

    Args:
        module: Mendix module name, e.g. "Production".
        element_type: Optional filter, e.g. "Entity", "Microflow", "Nanoflow", "Page",
            "Enumeration", "ScheduledEvent", "markdown", "pdf".
    """
    store = _store()
    records = store.records()
    if not records:
        return _empty_hint()
    by_type: dict[str, set] = defaultdict(set)
    for _, _, md in records:
        if str(md.get("module", "")).lower() != module.lower():
            continue
        t = str(md.get("doc_type", "document"))
        if element_type and t.lower() != element_type.lower():
            continue
        by_type[t].add(str(md.get("item") or md.get("source")))
    if not by_type:
        mods = sorted({str(md.get("module")) for _, _, md in records})
        return f"Nothing found for module {module!r}" + (f" and type {element_type!r}" if element_type else "") + \
            f". Known modules: {', '.join(mods)}"
    return "\n\n".join(f"{t} ({len(v)}):\n" + "\n".join(f"- {x}" for x in sorted(v)) for t, v in sorted(by_type.items()))


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True,
                                      openWorldHint=False))
def reindex_knowledge(force: bool = False) -> str:
    """Re-scan the local knowledge folder and index new or changed files.

    Args:
        force: Rebuild the whole index from scratch instead of only changed files.
    """
    from .ingest import ingest

    store = _store()
    lines: list[str] = []
    stats = ingest(_state["settings"], store, force=force, progress=lambda m: (lines.append(m), log.info(m)))
    detail = "\n".join(lines[-30:])
    return f"{stats.summary()}\nIndex now holds {store.count()} passages.\n{detail}".strip()


def main() -> None:
    _warm_in_background()
    mcp.run()  # stdio


if __name__ == "__main__":
    main()
