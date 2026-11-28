"""Extract searchable documentation straight from a Mendix project file (.mpr).

An .mpr file is a SQLite database. Every model "unit" (module, domain model,
microflow, page, enumeration, ...) is stored as a BSON document:

* MPR v1: in the `Contents` column of the `Unit` table.
* MPR v2 (Mendix 10.18+): in `mprcontents/**/<uuid>.mxunit` files next to the .mpr.

This module reads both layouts **read-only** (it works on a temporary copy, so it
is safe while Studio Pro has the project open) and turns the model into readable
text: one document per entity, microflow/nanoflow, page, enumeration, scheduled
event, etc., plus an overview document per module.

The Mendix storage format is not a public API, so this extractor is deliberately
defensive: anything it does not recognise is still indexed through a generic
"name + documentation + referenced elements" rendering instead of failing.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import tempfile
import uuid
from collections import defaultdict, deque
from pathlib import Path

from .loaders import Document

log = logging.getLogger(__name__)

# Keys whose string value is a qualified reference to another model element.
_REF_KEYS = {
    "Microflow", "Nanoflow", "Entity", "Page", "JavaAction", "JavaScriptAction", "Enumeration",
    "Association", "Attribute", "Snippet", "Layout", "Workflow", "Rule", "Constant",
    "Generalization", "Image", "UserRole", "ModuleRole", "ImportMapping", "ExportMapping",
    "MessageDefinition", "ReturnEntity", "RestOperation",
}
_SKIP_TYPES_SUFFIX = ("$ProjectDocument", "$Folder", "$ModuleSettings", "$ModuleSecurity")


# --------------------------------------------------------------------------- reading


def _key(raw) -> bytes | None:
    if raw is None:
        return None
    if isinstance(raw, uuid.UUID):
        return raw.bytes
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return bytes(raw)
    if isinstance(raw, str):
        try:
            return uuid.UUID(raw).bytes
        except ValueError:
            return raw.encode()
    return None


def _alt_keys(k: bytes) -> list[bytes]:
    """A GUID can be stored as RFC bytes or as .NET (little-endian) bytes; register both."""
    keys = [k]
    if len(k) == 16:
        u = uuid.UUID(bytes=k)
        keys.append(u.bytes_le)
        keys.append(uuid.UUID(bytes_le=k).bytes)
    return keys


def _decode(blob) -> dict | None:
    import bson

    try:
        return bson.decode(bytes(blob))
    except Exception as e:  # pragma: no cover - corrupt/unknown unit
        log.debug("Could not decode unit: %s", e)
        return None


def read_units(mpr_path: Path) -> dict[bytes, dict]:
    """Return {unit_id: {"container": id, "containment": str, "doc": dict}}."""
    mpr_path = Path(mpr_path)
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "model.mpr"
        shutil.copy2(mpr_path, copy)
        con = sqlite3.connect(f"file:{copy}?mode=ro", uri=True)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(Unit)")}
            has_contents = "Contents" in cols
            sel = "UnitID, ContainerID, ContainmentName" + (", Contents" if has_contents else "")
            rows = con.execute(f"SELECT {sel} FROM Unit").fetchall()
        finally:
            con.close()

    units: dict[bytes, dict] = {}
    for row in rows:
        uid, cid, containment = _key(row[0]), _key(row[1]), row[2]
        doc = _decode(row[3]) if has_contents and row[3] is not None else None
        units[uid] = {"container": cid, "containment": containment, "doc": doc}

    if not has_contents:  # MPR v2
        contents_dir = mpr_path.parent / "mprcontents"
        by_alt = {}
        for uid in units:
            for k in _alt_keys(uid):
                by_alt.setdefault(k, uid)
        for f in contents_dir.rglob("*.mxunit"):
            doc = _decode(f.read_bytes())
            if doc is None:
                continue
            uid = None
            for candidate in (_key(doc.get("$ID")), _key(f.stem)):
                if candidate is None:
                    continue
                for k in _alt_keys(candidate):
                    if k in by_alt:
                        uid = by_alt[k]
                        break
                if uid:
                    break
            if uid is None:
                uid = _key(doc.get("$ID")) or _key(f.stem)
                units[uid] = {"container": None, "containment": "", "doc": doc}
            else:
                units[uid]["doc"] = doc
    return units


def mpr_fingerprint(mpr_path: Path) -> str:
    """Cheap change detector covering the .mpr and (for v2) its mprcontents folder."""
    import hashlib

    mpr_path = Path(mpr_path)
    h = hashlib.sha256()
    st = mpr_path.stat()
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    contents = mpr_path.parent / "mprcontents"
    if contents.is_dir():
        for f in sorted(contents.rglob("*.mxunit")):
            s = f.stat()
            h.update(f"{f.name}:{s.st_size}:{s.st_mtime_ns}".encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- helpers


def _items(value) -> list:
    """Mendix BSON lists start with an int 'list kind' marker – keep only objects."""
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)]
    return []


def _short_type(t: str | None) -> str:
    if not t:
        return "Unknown"
    t = t.split("$")[-1]
    return t[:-4] if t.endswith("Impl") else t


def _text(value) -> str:
    """Read a Texts$Text (translations) or plain string."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for tr in _items(value.get("Items")) or _items(value.get("Translations")):
            if tr.get("Text"):
                return str(tr["Text"])
        if isinstance(value.get("Text"), str):
            return value["Text"]
    return ""


def _collect_refs(obj, out: dict[str, set], depth: int = 0) -> None:
    if depth > 60:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _REF_KEYS and isinstance(v, str) and "." in v:
                out[k].add(v)
            elif isinstance(v, (dict, list)):
                _collect_refs(v, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            _collect_refs(v, out, depth + 1)


def _refs_block(doc: dict, exclude: str = "") -> str:
    refs: dict[str, set] = defaultdict(set)
    _collect_refs(doc, refs)
    lines = []
    for kind in sorted(refs):
        vals = sorted(v for v in refs[kind] if v != exclude)
        if vals:
            lines.append(f"- {kind}: " + ", ".join(vals))
    return ("References:\n" + "\n".join(lines)) if lines else ""


def _datatype(t) -> str:
    if isinstance(t, str):
        return t
    if not isinstance(t, dict):
        return ""
    short = _short_type(t.get("$Type"))
    for suffix in ("AttributeType", "Type"):
        if short.endswith(suffix) and short != suffix:
            short = short[: -len(suffix)]
            break
    target = t.get("Entity") or t.get("Enumeration")
    return f"{short} ({target})" if target else short


# --------------------------------------------------------------------------- renderers


def _render_entity(ent: dict, module: str, entity_names: dict[bytes, str]) -> str:
    name = f"{module}.{ent.get('Name', '?')}"
    lines = [f"# Entity {name}", f"Module: {module}", "Element type: Entity (domain model)"]
    doc = (ent.get("Documentation") or "").strip()
    if doc:
        lines.append(f"\nDocumentation: {doc}")
    gen = ent.get("Generalization")
    if isinstance(gen, dict) and gen.get("Generalization"):
        lines.append(f"Generalization (inherits from): {gen['Generalization']}")
    elif isinstance(gen, dict) and _short_type(gen.get("$Type")) == "NoGeneralization":
        lines.append(f"Persistable: {gen.get('Persistable', True)}")

    attrs = _items(ent.get("Attributes"))
    if attrs:
        lines.append("\n## Attributes")
        for a in attrs:
            dtype = _datatype(a.get("NewType") or a.get("Type"))
            extra = f" – {a['Documentation'].strip()}" if (a.get("Documentation") or "").strip() else ""
            lines.append(f"- {a.get('Name', '?')}: {dtype}{extra}")

    rules = _items(ent.get("ValidationRules"))
    if rules:
        lines.append("\n## Validation rules")
        for r in rules:
            attr = r.get("Attribute", "")
            msg = _text(r.get("ErrorMessage"))
            lines.append(f"- {_short_type((r.get('RuleInfo') or {}).get('$Type'))} on {attr}: {msg}".rstrip(": "))

    handlers = _items(ent.get("EventHandlers"))
    if handlers:
        lines.append("\n## Event handlers")
        for h in handlers:
            lines.append(f"- {h.get('Moment', '')} {h.get('Event', '')}: {h.get('Microflow', '')}".strip())

    idx = _items(ent.get("Indexes"))
    if idx:
        lines.append(f"\nIndexes: {len(idx)}")
    return "\n".join(lines)


def _render_association(assoc: dict, module: str, entity_names: dict[bytes, str]) -> str:
    parent = entity_names.get(_key(assoc.get("ParentPointer")) or b"", "?")
    child = entity_names.get(_key(assoc.get("ChildPointer")) or b"", None) or assoc.get("Child", "?")
    kind = assoc.get("Type", "Reference")
    owner = assoc.get("Owner", "Default")
    doc = (assoc.get("Documentation") or "").strip()
    s = f"- {module}.{assoc.get('Name', '?')}: {parent} -> {child} ({kind}, owner: {owner})"
    return s + (f" – {doc}" if doc else "")


def _describe_activity(obj: dict) -> str:
    t = _short_type(obj.get("$Type"))
    caption = (obj.get("Caption") or "").strip() if isinstance(obj.get("Caption"), str) else _text(obj.get("Caption"))
    if t == "ActionActivity":
        action = obj.get("Action") or {}
        at = _short_type(action.get("$Type"))
        refs: dict[str, set] = defaultdict(set)
        _collect_refs(action, refs)
        target = ", ".join(sorted({v for vals in refs.values() for v in vals}))
        out_var = action.get("OutputVariableName") or action.get("VariableName") or ""
        parts = [at.replace("Action", "") or "Action"]
        if caption:
            parts.append(f'"{caption}"')
        if target:
            parts.append(f"[{target}]")
        if out_var:
            parts.append(f"-> ${out_var}")
        return " ".join(parts)
    if t in {"ExclusiveSplit", "InheritanceSplit"}:
        cond = obj.get("SplitCondition") or {}
        expr = cond.get("Expression") or cond.get("Microflow") or ""
        return f'Decision "{caption}"' + (f" (condition: {expr})" if expr else "")
    if t in {"LoopedActivity"}:
        src = obj.get("LoopSource") or {}
        return f"Loop over ${src.get('ListVariableName', obj.get('IteratedListVariableName', ''))}".rstrip("$")
    if t == "EndEvent":
        rv = obj.get("ReturnValue") or ""
        return "End" + (f" (returns {rv})" if rv else "")
    if t == "StartEvent":
        return "Start"
    if t == "ErrorEvent":
        return "Error end"
    if t == "ExclusiveMerge":
        return ""
    if t == "Annotation":
        return ""
    return f"{t}" + (f' "{caption}"' if caption else "")


def _ordered_objects(mf: dict) -> list[dict]:
    coll = mf.get("ObjectCollection") or {}
    objects = _items(coll.get("Objects"))
    by_id = {_key(o.get("$ID")): o for o in objects}
    edges: dict[bytes, list[bytes]] = defaultdict(list)
    for f in _items(mf.get("Flows")):
        o, d = _key(f.get("OriginPointer")), _key(f.get("DestinationPointer"))
        if o and d:
            edges[o].append(d)
    start = next((k for k, o in by_id.items() if _short_type(o.get("$Type")) == "StartEvent"), None)
    order, seen = [], set()
    if start is not None:
        q = deque([start])
        while q:
            k = q.popleft()
            if k in seen or k not in by_id:
                continue
            seen.add(k)
            order.append(by_id[k])
            q.extend(edges.get(k, []))
    order.extend(o for k, o in by_id.items() if k not in seen)
    return order


def _render_microflow(mf: dict, module: str, folder: str) -> str:
    kind = _short_type(mf.get("$Type"))
    name = f"{module}.{mf.get('Name', '?')}"
    lines = [f"# {kind} {name}", f"Module: {module}", f"Element type: {kind}"]
    if folder:
        lines.append(f"Folder: {folder}")
    doc = (mf.get("Documentation") or "").strip()
    if doc:
        lines.append(f"\nDocumentation: {doc}")

    objects = _ordered_objects(mf)
    params = [o for o in objects if _short_type(o.get("$Type")) in {"MicroflowParameterObject", "MicroflowParameter"}]
    if params:
        lines.append("\nParameters: " + ", ".join(
            f"{p.get('Name')} ({_datatype(p.get('VariableType') or p.get('ParameterType'))})" for p in params))
    rt = _datatype(mf.get("MicroflowReturnType") or mf.get("ReturnType"))
    if rt:
        lines.append(f"Returns: {rt}")
    roles = mf.get("AllowedModuleRoles")
    if isinstance(roles, list) and any(isinstance(r, str) for r in roles):
        lines.append("Allowed roles: " + ", ".join(r for r in roles if isinstance(r, str)))

    notes = [(_text(o.get("Caption")) or "").strip() for o in objects if _short_type(o.get("$Type")) == "Annotation"]
    notes = [n for n in notes if n]
    if notes:
        lines.append("\nAnnotations:\n" + "\n".join(f"- {n}" for n in notes))

    steps = [s for s in (_describe_activity(o) for o in objects
                         if _short_type(o.get("$Type")) not in {"MicroflowParameterObject", "MicroflowParameter"}) if s]
    if steps:
        lines.append("\n## Steps")
        lines.extend(f"{i}. {s}" for i, s in enumerate(steps, 1))
    refs = _refs_block(mf, exclude=name)
    if refs:
        lines.append("\n" + refs)
    return "\n".join(lines)


def _render_enumeration(en: dict, module: str) -> str:
    name = f"{module}.{en.get('Name', '?')}"
    lines = [f"# Enumeration {name}", f"Module: {module}", "Element type: Enumeration"]
    doc = (en.get("Documentation") or "").strip()
    if doc:
        lines.append(f"\nDocumentation: {doc}")
    vals = _items(en.get("Values"))
    if vals:
        lines.append("\nValues:")
        for v in vals:
            cap = _text(v.get("Caption"))
            lines.append(f"- {v.get('Name')}" + (f" ({cap})" if cap and cap != v.get("Name") else ""))
    return "\n".join(lines)


def _render_generic(doc: dict, module: str, folder: str) -> str:
    kind = _short_type(doc.get("$Type"))
    name = f"{module}.{doc.get('Name', '?')}"
    lines = [f"# {kind} {name}", f"Module: {module}", f"Element type: {kind}"]
    if folder:
        lines.append(f"Folder: {folder}")
    title = _text(doc.get("Title"))
    if title:
        lines.append(f"Title: {title}")
    for key in ("Url", "Interval", "IntervalType", "StartDateTime", "Enabled", "Value", "DefaultValue"):
        if doc.get(key) not in (None, "", []):
            lines.append(f"{key}: {doc[key]}")
    d = (doc.get("Documentation") or "").strip()
    if d:
        lines.append(f"\nDocumentation: {d}")
    refs = _refs_block(doc, exclude=name)
    if refs:
        lines.append("\n" + refs)
    return "\n".join(lines)


# --------------------------------------------------------------------------- main


def extract_mpr(mpr_path: Path, settings=None) -> list[Document]:
    include_marketplace = getattr(settings, "mpr_include_marketplace", False)
    skip_modules = set(getattr(settings, "mpr_skip_modules", ["System"]))

    units = read_units(Path(mpr_path))

    def is_module(u):
        return u.get("doc") and _short_type(u["doc"].get("$Type")) == "Module"

    def locate(uid: bytes) -> tuple[str | None, str, bool]:
        """Walk up containers → (module name, folder path, from_marketplace)."""
        folders, cur, hops = [], units.get(uid, {}).get("container"), 0
        while cur is not None and cur in units and hops < 50:
            u = units[cur]
            d = u.get("doc") or {}
            t = _short_type(d.get("$Type"))
            if t == "Module":
                return d.get("Name"), "/".join(reversed(folders)), bool(d.get("FromAppStore"))
            if t == "Folder" and d.get("Name"):
                folders.append(d["Name"])
            cur, hops = u.get("container"), hops + 1
        return None, "/".join(reversed(folders)), False

    docs: list[Document] = []
    overview: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    module_docs: dict[str, str] = {}

    for uid, u in units.items():
        if is_module(u):
            name = u["doc"].get("Name")
            if u["doc"].get("FromAppStore") and not include_marketplace:
                skip_modules.add(name)
            module_docs[name] = (u["doc"].get("Documentation") or "").strip()

    for uid, u in units.items():
        d = u.get("doc")
        if not d or is_module(u):
            continue
        t = d.get("$Type", "")
        if t.endswith(_SKIP_TYPES_SUFFIX):
            continue
        module, folder, _ = locate(uid)
        if module is None or module in skip_modules:
            continue
        kind = _short_type(t)

        def add(text: str, item: str, element: str):
            docs.append(Document(text, {
                "module": module, "title": f"{element} {item}", "doc_type": element,
                "item": item, "folder": folder,
            }))
            overview[module][element].append(item.split(".", 1)[-1])

        try:
            if kind == "DomainModel":
                entity_names = {}
                for ent in _items(d.get("Entities")):
                    for k in _alt_keys(_key(ent.get("$ID")) or b""):
                        entity_names[k] = f"{module}.{ent.get('Name')}"
                for ent in _items(d.get("Entities")):
                    add(_render_entity(ent, module, entity_names), f"{module}.{ent.get('Name')}", "Entity")
                assoc_lines = [_render_association(a, module, entity_names)
                               for a in _items(d.get("Associations")) + _items(d.get("CrossAssociations"))]
                if assoc_lines:
                    add(f"# Associations in module {module}\nModule: {module}\nElement type: Associations\n\n"
                        + "\n".join(assoc_lines), f"{module}.Associations", "Associations")
                if (d.get("Documentation") or "").strip():
                    add(f"# Domain model of {module}\n{d['Documentation'].strip()}", f"{module}.DomainModel", "DomainModel")
            elif kind in {"Microflow", "Nanoflow", "Rule"}:
                add(_render_microflow(d, module, folder), f"{module}.{d.get('Name')}", kind)
            elif kind == "Enumeration":
                add(_render_enumeration(d, module), f"{module}.{d.get('Name')}", kind)
            elif d.get("Name"):
                add(_render_generic(d, module, folder), f"{module}.{d.get('Name')}", kind)
        except Exception as e:  # never let one odd unit break the whole import
            log.warning("Skipping unit %s (%s): %s", d.get("Name"), t, e)

    for module, kinds in sorted(overview.items()):
        lines = [f"# Module {module} – overview", f"Module: {module}", "Element type: Module"]
        if module_docs.get(module):
            lines.append(f"\nDocumentation: {module_docs[module]}")
        for element, names in sorted(kinds.items()):
            lines.append(f"\n## {element} ({len(names)})")
            lines.append(", ".join(sorted(names)))
        docs.append(Document("\n".join(lines), {
            "module": module, "title": f"Module {module} overview", "doc_type": "Module", "item": module,
        }))
    log.info("Extracted %d documents from %s", len(docs), mpr_path)
    return docs
