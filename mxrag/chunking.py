"""Heading-aware chunking.

Each chunk is prefixed with a short breadcrumb (module, title, section path) so that
a chunk like "Status changes to Released" still carries *which* process it belongs to –
this noticeably improves retrieval on large apps with many similar modules.
"""

from __future__ import annotations

import hashlib
import re

from .loaders import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def split_sections(text: str) -> list[tuple[list[str], str]]:
    """Split Markdown into (heading_path, body) sections. Ignores '#' inside code fences."""
    sections: list[tuple[list[str], str]] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    in_code = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(([h for _, h in path], body))
        buf.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path = [(lvl, h) for lvl, h in path if lvl < level]
            path.append((level, m.group(2).strip()))
        else:
            buf.append(line)
    flush()
    return sections


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Greedy paragraph packing; long paragraphs are split on sentences, then hard-split."""
    text = text.strip()
    overlap = max(0, min(overlap, size // 2))
    if len(text) <= size:
        return [text] if text else []

    # (text, separator-before) pieces: paragraphs, then lines, then sentences, then hard splits.
    pieces: list[tuple[str, str]] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            pieces.append((para, "\n\n"))
            continue
        sep = "\n\n"
        for line in para.splitlines():
            line = line.rstrip()
            if not line.strip():
                continue
            # split on sentence ends, but not after list numbers like "1."
            for sentence in (re.split(r"(?<=[A-Za-z)\]`*][.!?])\s+", line) if len(line) > size else [line]):
                while len(sentence) > size:
                    pieces.append((sentence[:size], sep))
                    sentence = sentence[size - overlap:]
                    sep = " "
                if sentence.strip():
                    pieces.append((sentence, sep))
                sep = " "
            sep = "\n"

    chunks: list[str] = []
    cur = ""
    for p, sep in pieces:
        if cur and len(cur) + len(p) + 2 > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            # start the tail at a word boundary
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            cur = (tail + sep + p) if tail else p
        else:
            cur = (cur + sep + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def chunk_document(doc: Document, size: int = 1200, overlap: int = 150) -> list[Document]:
    meta = doc.metadata
    title = meta.get("title", "")
    module = meta.get("module", "General")
    out: list[Document] = []

    for path, body in split_sections(doc.text) or [([], doc.text)]:
        # Drop the document title from the path if it is the H1.
        crumbs = [p for p in path if p != title]
        section = " > ".join(crumbs)
        header = f"[Module: {module}] {title}" + (f" > {section}" if section else "")
        for piece in chunk_text(body, size, overlap):
            md = dict(meta)
            if section:
                md["section"] = section
            out.append(Document(f"{header}\n{piece}", md))

    for i, c in enumerate(out):
        c.metadata["chunk"] = i
        key = f"{meta.get('source', '')}|{meta.get('item', '')}|{meta.get('page', '')}|{i}|{c.text}"
        c.metadata["id"] = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
    return out
