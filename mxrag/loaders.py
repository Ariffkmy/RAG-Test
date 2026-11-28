"""Turn files in the knowledge folder into `Document`s (text + metadata).

Supported: Markdown, text, PDF, Word (.docx), HTML (e.g. Studio Pro's
"Generate Documentation" output), CSV, JSON, YAML and Mendix project files (.mpr).
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import yaml

SUPPORTED_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".pdf", ".docx", ".html", ".htm",
    ".csv", ".json", ".yaml", ".yml", ".mpr",
}


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def split_front_matter(text: str) -> tuple[dict, str]:
    """Parse an optional YAML front-matter block at the top of a Markdown file."""
    m = _FRONT_MATTER.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
        if not isinstance(meta, dict):
            meta = {}
    except yaml.YAMLError:
        meta = {}
    return meta, text[m.end():]


def guess_module(path: Path, root: Path) -> str:
    """Files in knowledge/<Module>/... belong to <Module>; files in the root are 'General'."""
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        return "General"
    return rel.parts[0] if len(rel.parts) > 1 else "General"


def _first_heading(text: str) -> str | None:
    m = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else None


class _HTMLToMarkdown(HTMLParser):
    """Very small HTML → Markdown-ish converter (keeps headings, list items, table rows)."""

    _SKIP = {"script", "style", "head", "nav", "footer"}

    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self._skip_depth = 0
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in {"p", "div", "br", "section"}:
            self.out.append("\n")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "tr":
            self._row = []
        elif tag in {"td", "th"}:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif re.fullmatch(r"h[1-6]", tag):
            self.out.append("\n")
        elif tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.out.append("\n| " + " | ".join(self._row) + " |")
            self._row = None

    def handle_data(self, data):
        if self._skip_depth:
            return
        if self._cell is not None:
            self._cell.append(data)
        else:
            self.out.append(data)

    def text(self) -> str:
        txt = "".join(self.out)
        txt = re.sub(r"[ \t]+", " ", txt)
        return re.sub(r"\n\s*\n\s*\n+", "\n\n", txt).strip()


# --------------------------------------------------------------------------- loaders

def _load_markdown(path: Path, root: Path) -> list[Document]:
    meta, body = split_front_matter(path.read_text(encoding="utf-8", errors="replace"))
    md = {
        "module": str(meta.get("module") or guess_module(path, root)),
        "title": str(meta.get("title") or _first_heading(body) or path.stem),
        "doc_type": str(meta.get("type") or "markdown"),
    }
    if meta.get("tags"):
        md["tags"] = ", ".join(map(str, meta["tags"])) if isinstance(meta["tags"], list) else str(meta["tags"])
    return [Document(body, md)]


def _load_text(path: Path, root: Path) -> list[Document]:
    return [Document(path.read_text(encoding="utf-8", errors="replace"),
                     {"module": guess_module(path, root), "title": path.stem, "doc_type": "text"})]


def _load_pdf(path: Path, root: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(text, {"module": guess_module(path, root), "title": path.stem,
                                        "doc_type": "pdf", "page": i}))
    return docs


def _load_docx(path: Path, root: Path) -> list[Document]:
    import docx

    d = docx.Document(str(path))
    lines: list[str] = []
    for p in d.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style = (p.style.name or "").lower() if p.style is not None else ""
        m = re.match(r"heading (\d)", style)
        if m:
            lines.append("\n" + "#" * int(m.group(1)) + " " + text)
        elif style == "title":
            lines.append("# " + text)
        elif "list" in style:
            lines.append("- " + text)
        else:
            lines.append(text)
    for table in d.tables:
        lines.append("")
        for row in table.rows:
            lines.append("| " + " | ".join(c.text.strip() for c in row.cells) + " |")
    body = "\n".join(lines)
    return [Document(body, {"module": guess_module(path, root),
                            "title": _first_heading(body) or path.stem, "doc_type": "docx"})]


def _load_html(path: Path, root: Path) -> list[Document]:
    parser = _HTMLToMarkdown()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    body = parser.text()
    return [Document(body, {"module": guess_module(path, root),
                            "title": _first_heading(body) or path.stem, "doc_type": "html"})]


def _load_csv(path: Path, root: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))
    lines = [f"Row {i}: " + "; ".join(f"{k}={v}" for k, v in r.items() if v not in (None, ""))
             for i, r in enumerate(rows, start=1)]
    return [Document("\n".join(lines), {"module": guess_module(path, root), "title": path.stem, "doc_type": "csv"})]


def _load_structured(path: Path, root: Path) -> list[Document]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    data = json.loads(raw) if path.suffix.lower() == ".json" else yaml.safe_load(raw)
    module = guess_module(path, root)
    if isinstance(data, dict) and isinstance(data.get("module"), str):
        module = data["module"]
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120)
    return [Document(body, {"module": module, "title": path.stem, "doc_type": path.suffix.lstrip(".").lower()})]


def load_file(path: Path, root: Path, settings=None) -> list[Document]:
    ext = path.suffix.lower()
    if ext in {".md", ".markdown"}:
        docs = _load_markdown(path, root)
    elif ext == ".txt":
        docs = _load_text(path, root)
    elif ext == ".pdf":
        docs = _load_pdf(path, root)
    elif ext == ".docx":
        docs = _load_docx(path, root)
    elif ext in {".html", ".htm"}:
        docs = _load_html(path, root)
    elif ext == ".csv":
        docs = _load_csv(path, root)
    elif ext in {".json", ".yaml", ".yml"}:
        docs = _load_structured(path, root)
    elif ext == ".mpr":
        from .mendix_mpr import extract_mpr

        docs = extract_mpr(path, settings=settings)
    else:
        return []
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    for d in docs:
        d.metadata.setdefault("source", rel)
        d.metadata["source"] = rel
    return [d for d in docs if d.text.strip()]


def iter_knowledge_files(root: Path):
    """All supported files under root, skipping folders/files starting with '_' or '.'."""
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(p.startswith((".", "_")) for p in rel_parts):
            continue
        if "mprcontents" in rel_parts:  # MPR v2 storage folder, read via the .mpr file
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path
