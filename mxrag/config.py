"""Central configuration. Every value can be overridden with an environment
variable (or a line in a `.env` file at the project root)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Project root (folder containing app.py). Relative paths in .env / defaults are resolved
# against it, so the MCP server works no matter which folder Claude starts it from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # python-dotenv is optional
    pass


def _project_path(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in _env(name, default).split(",") if x.strip()]


@dataclass
class Settings:
    # Where your Mendix documentation / exports live, and where the index is stored.
    knowledge_dir: Path = field(default_factory=lambda: _project_path(_env("MXRAG_KNOWLEDGE_DIR", "knowledge")))
    data_dir: Path = field(default_factory=lambda: _project_path(_env("MXRAG_DATA_DIR", "data")))
    collection: str = field(default_factory=lambda: _env("MXRAG_COLLECTION", "mendix_knowledge"))

    # Embeddings: "fastembed" (default – small ONNX model, runs on CPU, no extra app needed)
    # or "ollama" (uses MXRAG_EMBED_MODEL served by a local Ollama).
    embed_backend: str = field(default_factory=lambda: _env("MXRAG_EMBED_BACKEND", "fastembed").lower())
    fastembed_model: str = field(default_factory=lambda: _env("MXRAG_FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"))

    # Optional local Ollama server (only for the Streamlit/terminal chat or embed_backend=ollama).
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434").rstrip("/"))
    llm_model: str = field(default_factory=lambda: _env("MXRAG_LLM_MODEL", "llama3.1:8b"))
    embed_model: str = field(default_factory=lambda: _env("MXRAG_EMBED_MODEL", "nomic-embed-text"))
    # nomic-embed-text expects task prefixes; set both to "" for models that don't (e.g. bge-m3).
    embed_doc_prefix: str = field(default_factory=lambda: _env("MXRAG_EMBED_DOC_PREFIX", "search_document: "))
    embed_query_prefix: str = field(default_factory=lambda: _env("MXRAG_EMBED_QUERY_PREFIX", "search_query: "))
    embed_batch_size: int = field(default_factory=lambda: int(_env("MXRAG_EMBED_BATCH", "32")))

    # Generation
    temperature: float = field(default_factory=lambda: float(_env("MXRAG_TEMPERATURE", "0.1")))
    num_ctx: int = field(default_factory=lambda: int(_env("MXRAG_NUM_CTX", "8192")))
    keep_alive: str = field(default_factory=lambda: _env("MXRAG_KEEP_ALIVE", "30m"))
    # Rewrite follow-up questions ("and what about its status?") into standalone ones before retrieval.
    condense_question: bool = field(default_factory=lambda: _env_bool("MXRAG_CONDENSE_QUESTION", True))
    history_turns: int = field(default_factory=lambda: int(_env("MXRAG_HISTORY_TURNS", "3")))

    # Chunking / retrieval
    chunk_size: int = field(default_factory=lambda: int(_env("MXRAG_CHUNK_SIZE", "1200")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("MXRAG_CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(_env("MXRAG_TOP_K", "6")))
    # Weight of keyword (BM25) vs. semantic results in the fused ranking. 0 = vector only.
    bm25_weight: float = field(default_factory=lambda: float(_env("MXRAG_BM25_WEIGHT", "1.0")))
    # Cross-encoder reranking of the top candidates (local, CPU). See rerank.py.
    rerank: bool = field(default_factory=lambda: _env_bool("MXRAG_RERANK", True))
    rerank_model: str = field(default_factory=lambda: _env("MXRAG_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2"))
    rerank_candidates: int = field(default_factory=lambda: int(_env("MXRAG_RERANK_CANDIDATES", "30")))

    # Mendix .mpr extraction
    mpr_include_marketplace: bool = field(default_factory=lambda: _env_bool("MXRAG_MPR_INCLUDE_MARKETPLACE", False))
    mpr_skip_modules: list[str] = field(default_factory=lambda: _env_list("MXRAG_MPR_SKIP_MODULES", "System"))

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"


def load_settings(**overrides) -> Settings:
    s = Settings()
    for k, v in overrides.items():
        if v is not None:
            # CLI paths are relative to the current folder, like any command-line tool.
            setattr(s, k, Path(v).expanduser().resolve() if k in {"knowledge_dir", "data_dir"} else v)
    return s
