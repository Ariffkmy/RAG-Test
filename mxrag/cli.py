"""Command line interface.

    python -m mxrag doctor              # check Ollama + models
    python -m mxrag ingest [--force]    # index ./knowledge
    python -m mxrag search "query"      # retrieval only (shows timings)
    python -m mxrag ask "question"      # one-shot answer
    python -m mxrag chat                # interactive chat in the terminal
    python -m mxrag stats
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from .config import load_settings
from .rag import RAGPipeline, format_source


def _components(settings, rerank: bool = False):
    from .embeddings import make_embedder
    from .llm import OllamaLLM
    from .rerank import make_reranker
    from .store import HybridStore

    store = HybridStore(settings, make_embedder(settings), make_reranker(settings) if rerank else None)
    return store, OllamaLLM(settings)


def cmd_doctor(settings, args) -> int:
    from .embeddings import embedder_label, make_embedder
    from .llm import check_ollama

    print(f"Knowledge dir  : {settings.knowledge_dir}")
    print(f"Index dir      : {settings.chroma_dir}")
    print(f"Embeddings     : {embedder_label(settings)}")
    rc = 0
    try:
        t = time.perf_counter()
        dim = len(make_embedder(settings).embed_query("work order release"))
        print(f"  -> OK ({dim} dims, {time.perf_counter() - t:.1f}s incl. model load)")
    except Exception as e:
        print(f"  -> FAILED: {e}")
        rc = 1
    if settings.rerank:
        print(f"Reranker       : {settings.rerank_model}")
        try:
            from .rerank import FastEmbedReranker

            t = time.perf_counter()
            FastEmbedReranker(settings).score("test", ["test passage"])
            print(f"  -> OK ({time.perf_counter() - t:.1f}s incl. model load)")
        except Exception as e:
            print(f"  -> FAILED (search still works, without reranking): {e}")
    else:
        print("Reranker       : disabled (MXRAG_RERANK=false)")
    ok, msg, _ = check_ollama(settings)
    need = settings.embed_backend == "ollama"
    print(f"Ollama         : {msg}" + ("" if need else "  (optional – only for `chat`/`ask`/Streamlit UI)"))
    if need and not (ok and msg == "OK"):
        rc = 1
    try:
        import mcp  # noqa: F401
        print("MCP SDK        : installed")
    except ImportError:
        print("MCP SDK        : missing → pip install -r requirements.txt")
        rc = 1
    return rc


def _desktop_config_path():
    import os
    import platform
    from pathlib import Path

    system = platform.system()
    if system == "Darwin":
        return Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
    if system == "Windows":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming")) / "Claude/claude_desktop_config.json"
    return Path.home() / ".config/Claude/claude_desktop_config.json"


def cmd_mcp(settings, args) -> int:
    from .mcp_server import main as serve

    serve()
    return 0


def cmd_mcp_config(settings, args) -> int:
    import json
    import shutil

    from .config import PROJECT_ROOT

    python = sys.executable
    launcher = str(PROJECT_ROOT / "mendix_mcp.py")
    entry = {"command": python, "args": [launcher]}
    cfg_path = _desktop_config_path()

    if args.install:
        cfg = {}
        if cfg_path.exists():
            text = cfg_path.read_text(encoding="utf-8").strip()
            cfg = json.loads(text) if text else {}
            backup = cfg_path.with_name(cfg_path.name + ".bak")
            shutil.copy2(cfg_path, backup)
            print(f"Backed up existing config to {backup}")
        cfg.setdefault("mcpServers", {})[args.name] = entry
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"Added '{args.name}' to {cfg_path}")
        print("Now fully quit and reopen the Claude desktop app.")
        return 0

    print("── Claude desktop app ─────────────────────────────────────────────")
    print(f"Add this to {cfg_path}")
    print("(Claude app → Settings → Developer → Edit Config), or run: python -m mxrag mcp-config --install\n")
    print(json.dumps({"mcpServers": {args.name: entry}}, indent=2))
    print("\n── Claude Code (terminal) ─────────────────────────────────────────")
    q = (lambda x: f'"{x}"') if " " in python + launcher else (lambda x: x)
    print(f"claude mcp add --scope user {args.name} -- {q(python)} {q(launcher)}")
    return 0


def cmd_ingest(settings, args) -> int:
    from .ingest import ingest

    store, _ = _components(settings)
    stats = ingest(settings, store, force=args.force)
    print(stats.summary())
    print(f"Index now holds {store.count()} chunks across modules: {', '.join(store.modules()) or '-'}")
    if settings.rerank:  # download/cache the reranker now, not during Claude's first search
        from .rerank import make_reranker

        print("Reranker ready." if make_reranker(settings) else "Reranker unavailable – search will skip reranking.")
    return 1 if stats.failed else 0


def cmd_stats(settings, args) -> int:
    store, _ = _components(settings)
    print(f"Chunks : {store.count()}")
    print(f"Modules: {', '.join(store.modules()) or '-'}")
    return 0


def cmd_search(settings, args) -> int:
    store, _ = _components(settings, rerank=not args.no_rerank)
    store.warmup()
    if store.reranker:  # load the model before timing
        store.reranker.score("warm up", ["warm up"])
    t = time.perf_counter()
    hits = store.search(args.query, args.k or settings.top_k, module=args.module)
    ms = (time.perf_counter() - t) * 1000
    for i, h in enumerate(hits, 1):
        rr = f" rerank={h.rerank_score:.3f}" if h.rerank_score is not None else (" (exact name)" if h.score >= 1 else "")
        print(f"\n[{i}]{rr} fused={h.score:.4f} vec={h.vector_rank} kw={h.keyword_rank} "
              f"module={h.metadata.get('module')} | {format_source(h)}")
        print("    " + h.text[:300].replace("\n", "\n    "))
    print(f"\n{len(hits)} hits in {ms:.0f} ms" + (" (with reranking)" if store.reranker else " (no reranking)"))
    return 0


def _print_answer(rag: RAGPipeline, question: str, history: list[dict], module: str | None) -> str:
    r, stream = rag.answer_stream(question, history, module)
    if r.query != question:
        print(f"(searching for: {r.query})")
    out = []
    for piece in stream:
        out.append(piece)
        print(piece, end="", flush=True)
    print("\n\nSources:")
    for i, h in enumerate(r.hits, 1):
        print(f"  [{i}] {format_source(h)}")
    return "".join(out)


def cmd_ask(settings, args) -> int:
    store, llm = _components(settings, rerank=True)
    _print_answer(RAGPipeline(settings, store, llm), args.question, [], args.module)
    return 0


def cmd_chat(settings, args) -> int:
    store, llm = _components(settings, rerank=True)
    rag = RAGPipeline(settings, store, llm)
    store.warmup()
    llm.warmup()
    history: list[dict] = []
    module = args.module
    print("Mendix knowledge chat. Commands: /module <name|all>, /reset, /quit\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q in {"/quit", "/exit"}:
            return 0
        if q == "/reset":
            history.clear()
            print("History cleared.")
            continue
        if q.startswith("/module"):
            name = q.split(maxsplit=1)[1] if len(q.split()) > 1 else "all"
            module = None if name.lower() == "all" else name
            print(f"Module filter: {module or 'all modules'}")
            continue
        print("bot> ", end="")
        answer = _print_answer(rag, q, history, module)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
        print()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mxrag", description="Local RAG chatbot for your Mendix application")
    p.add_argument("--knowledge-dir", help="folder with your documentation (default: ./knowledge)")
    p.add_argument("--data-dir", help="folder for the local index (default: ./data)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check embeddings, MCP SDK and (optional) Ollama")
    sub.add_parser("mcp", help="run the MCP server on stdio (Claude starts this)")
    s = sub.add_parser("mcp-config", help="print / install the Claude desktop + Claude Code config")
    s.add_argument("--install", action="store_true", help="write it into claude_desktop_config.json (backup kept)")
    s.add_argument("--name", default="mendix-knowledge")
    s = sub.add_parser("ingest", help="index (or re-index changed) files")
    s.add_argument("--force", action="store_true", help="rebuild the whole index")
    sub.add_parser("stats", help="show index statistics")
    s = sub.add_parser("search", help="retrieval only")
    s.add_argument("query")
    s.add_argument("-k", type=int)
    s.add_argument("-m", "--module")
    s.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder (compare rankings)")
    s = sub.add_parser("ask", help="ask one question")
    s.add_argument("question")
    s.add_argument("-m", "--module")
    s = sub.add_parser("chat", help="interactive terminal chat")
    s.add_argument("-m", "--module")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    settings = load_settings(knowledge_dir=args.knowledge_dir, data_dir=args.data_dir)
    handler = {"doctor": cmd_doctor, "mcp": cmd_mcp, "mcp-config": cmd_mcp_config, "ingest": cmd_ingest, "stats": cmd_stats,
               "search": cmd_search, "ask": cmd_ask, "chat": cmd_chat}[args.cmd]
    try:
        return handler(settings, args)
    except Exception as e:
        import requests

        if isinstance(e, requests.ConnectionError):
            print(f"Cannot reach Ollama at {settings.ollama_url}. Start it with `ollama serve`.", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
