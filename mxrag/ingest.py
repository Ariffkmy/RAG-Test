"""Incremental indexing of the knowledge folder.

Only new or changed files are (re-)embedded; deleted files are removed from the
index. A small manifest (data/manifest.json) remembers what was indexed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_document
from .loaders import iter_knowledge_files, load_file

log = logging.getLogger(__name__)


@dataclass
class IngestStats:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    failed: dict[str, str] = field(default_factory=dict)
    chunks: int = 0
    seconds: float = 0.0

    def summary(self) -> str:
        s = (f"{len(self.added)} added, {len(self.updated)} updated, {len(self.removed)} removed, "
             f"{self.unchanged} unchanged – {self.chunks} chunks embedded in {self.seconds:.1f}s")
        if self.failed:
            s += f"\n{len(self.failed)} failed: " + "; ".join(f"{k}: {v}" for k, v in self.failed.items())
        return s


def _fingerprint(path: Path) -> str:
    if path.suffix.lower() == ".mpr":
        from .mendix_mpr import mpr_fingerprint

        return mpr_fingerprint(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_manifest(p: Path) -> dict:
    """{"embedder": "<label>", "files": {rel_path: {...}}}"""
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if "files" in data:
                return data
            return {"embedder": None, "files": data}  # pre-0.2 format
        except json.JSONDecodeError:
            pass
    return {"embedder": None, "files": {}}


def ingest(settings, store, force: bool = False, progress=print) -> IngestStats:
    t0 = time.perf_counter()
    root = settings.knowledge_dir
    if not root.exists():
        root.mkdir(parents=True)
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    from .embeddings import embedder_label

    label = embedder_label(settings)
    saved = _load_manifest(settings.manifest_path)
    if saved["embedder"] not in (None, label) and not force:
        progress(f"Embedding model changed ({saved['embedder']} -> {label}); rebuilding the index.")
        force = True
    if force:
        store.reset()
        manifest: dict = {}
    else:
        manifest = saved["files"]
        if manifest and store.count() == 0:  # index was deleted but manifest kept
            manifest = {}

    stats = IngestStats()
    seen: set[str] = set()
    for path in iter_knowledge_files(root):
        rel = path.resolve().relative_to(root.resolve()).as_posix()
        seen.add(rel)
        try:
            fp = _fingerprint(path)
            if manifest.get(rel, {}).get("fingerprint") == fp:
                stats.unchanged += 1
                continue
            is_update = rel in manifest
            progress(f"{'Updating' if is_update else 'Indexing'} {rel} ...")
            docs = load_file(path, root, settings)
            chunks = [c for d in docs for c in chunk_document(d, settings.chunk_size, settings.chunk_overlap)]
            store.delete_source(rel)
            if chunks:
                store.add(chunks)
            manifest[rel] = {"fingerprint": fp, "chunks": len(chunks), "indexed_at": time.time()}
            stats.chunks += len(chunks)
            (stats.updated if is_update else stats.added).append(rel)
        except Exception as e:
            log.exception("Failed to index %s", rel)
            stats.failed[rel] = str(e)
            progress(f"  ! failed: {e}")

    for rel in sorted(set(manifest) - seen):
        progress(f"Removing {rel} (file no longer exists)")
        store.delete_source(rel)
        manifest.pop(rel)
        stats.removed.append(rel)

    settings.manifest_path.write_text(
        json.dumps({"embedder": label, "files": manifest}, indent=2), encoding="utf-8")
    store.invalidate()
    stats.seconds = time.perf_counter() - t0
    return stats
