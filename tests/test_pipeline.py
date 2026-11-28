import shutil
import sqlite3
import uuid
from pathlib import Path

import bson
import pytest

from mxrag.chunking import chunk_document, chunk_text, split_sections
from mxrag.config import load_settings
from mxrag.embeddings import HashEmbedder
from mxrag.ingest import ingest
from mxrag.loaders import Document
from mxrag.mendix_mpr import extract_mpr
from mxrag.rag import RAGPipeline
from mxrag.store import HybridStore, tokenize

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "knowledge"


@pytest.fixture
def env(tmp_path):
    kdir = tmp_path / "knowledge"
    shutil.copytree(EXAMPLES, kdir)
    s = load_settings(knowledge_dir=kdir, data_dir=tmp_path / "data")
    s.embed_backend = "hash"
    store = HybridStore(s, HashEmbedder())
    return s, store


def test_tokenize_splits_mendix_identifiers():
    toks = tokenize("ACT_WorkOrder_Release Inventory.StockItem")
    for t in ["act_workorder_release", "workorder", "work", "order", "release", "inventory", "stockitem", "stock"]:
        assert t in toks


def test_split_sections_and_chunk():
    secs = split_sections("# T\nintro\n## A\naaa\n```\n# not a heading\n```\n### B\nbbb")
    assert [p for p, _ in secs] == [["T"], ["T", "A"], ["T", "A", "B"]]
    long = "\n\n".join(f"Paragraph {i} " + "word " * 50 for i in range(20))
    chunks = chunk_text(long, 500, 50)
    assert len(chunks) > 3 and all(len(c) <= 600 for c in chunks)


def test_chunk_breadcrumb():
    d = Document("# Title\n## Flow\nstep one", {"module": "Production", "title": "Title", "source": "x.md"})
    c = chunk_document(d)
    assert c[0].text.startswith("[Module: Production] Title > Flow")
    assert c[0].metadata["section"] == "Flow" and c[0].metadata["id"]


def test_ingest_incremental_and_search(env):
    s, store = env
    st = ingest(s, store, progress=lambda m: None)
    assert len(st.added) == 3 and st.chunks > 0 and not st.failed
    assert set(store.modules()) == {"Production", "Quality", "Inventory"}

    # unchanged → nothing re-embedded
    st2 = ingest(s, store, progress=lambda m: None)
    assert st2.unchanged == 3 and st2.chunks == 0

    # exact identifier lookup via keyword side of the hybrid search
    hits = store.search("ACT_WorkOrder_Release", k=3)
    assert hits and hits[0].metadata["module"] == "Production"

    hits = store.search("NCR disposition scrap", k=3, module="Quality")
    assert hits and all(h.metadata["module"] == "Quality" for h in hits)

    # modify + delete
    p = s.knowledge_dir / "Inventory" / "stock.md"
    p.write_text(p.read_text() + "\n\n## Cycle counting\nCycle counts run weekly via SE_CycleCount.\n")
    (s.knowledge_dir / "Quality" / "inspections.md").unlink()
    st3 = ingest(s, store, progress=lambda m: None)
    assert st3.updated == ["Inventory/stock.md"] and st3.removed == ["Quality/inspections.md"]
    assert "Quality" not in store.modules()
    assert "SE_CycleCount" in store.search("SE_CycleCount", k=1)[0].text


def test_rag_messages_contain_context(env):
    s, store = env
    ingest(s, store, progress=lambda m: None)

    class FakeLLM:
        def stream(self, messages, **kw):
            self.messages = messages
            yield "ok"

        def complete(self, messages, **kw):
            return "standalone"

    llm = FakeLLM()
    s.condense_question = False
    rag = RAGPipeline(s, store, llm)
    r, stream = rag.answer_stream("Which microflow reserves materials?")
    assert "".join(stream) == "ok"
    user_msg = llm.messages[-1]["content"]
    assert "[1]" in user_msg and "SUB_ReserveMaterials" in user_msg


# ----------------------------------------------------------------- synthetic .mpr


def _id():
    return uuid.uuid4().bytes


def _make_mpr(path: Path):
    mod_id, dm_id, mf_id, folder_id, enum_id, ms_id = (_id() for _ in range(6))
    ent_wo, ent_line = _id(), _id()
    start, act, split, end = (_id() for _ in range(4))
    units = [
        (mod_id, None, "Modules", {"$ID": mod_id, "$Type": "Projects$ModuleImpl", "Name": "Production",
                                   "Documentation": "Shop floor production.", "FromAppStore": False}),
        (ms_id, None, "Modules", {"$ID": ms_id, "$Type": "Projects$ModuleImpl", "Name": "Atlas_Core",
                                  "FromAppStore": True}),
        (dm_id, mod_id, "DomainModel", {
            "$ID": dm_id, "$Type": "DomainModels$DomainModel", "Documentation": "",
            "Entities": [3,
                         {"$ID": ent_wo, "$Type": "DomainModels$EntityImpl", "Name": "WorkOrder",
                          "Documentation": "A production work order.",
                          "Attributes": [3,
                                         {"$Type": "DomainModels$Attribute", "Name": "PlannedQty",
                                          "NewType": {"$Type": "DomainModels$DecimalAttributeType"}},
                                         {"$Type": "DomainModels$Attribute", "Name": "Status",
                                          "NewType": {"$Type": "DomainModels$EnumerationAttributeType",
                                                      "Enumeration": "Production.ENUM_WorkOrderStatus"}}]},
                         {"$ID": ent_line, "$Type": "DomainModels$EntityImpl", "Name": "Line", "Attributes": [3]}],
            "Associations": [3, {"$Type": "DomainModels$Association", "Name": "WorkOrder_Line",
                                 "ParentPointer": ent_wo, "ChildPointer": ent_line, "Type": "Reference"}],
        }),
        (folder_id, mod_id, "Folders", {"$ID": folder_id, "$Type": "Projects$Folder", "Name": "WorkOrder"}),
        (mf_id, folder_id, "Documents", {
            "$ID": mf_id, "$Type": "Microflows$Microflow", "Name": "ACT_WorkOrder_Release",
            "Documentation": "Releases a planned work order.",
            "ObjectCollection": {"$Type": "Microflows$MicroflowObjectCollection", "Objects": [3,
                {"$ID": end, "$Type": "Microflows$EndEvent"},
                {"$ID": act, "$Type": "Microflows$ActionActivity", "Caption": "Reserve materials",
                 "Action": {"$Type": "Microflows$MicroflowCallAction",
                            "MicroflowCall": {"Microflow": "Inventory.SUB_ReserveMaterials"},
                            "OutputVariableName": "Reserved"}},
                {"$ID": start, "$Type": "Microflows$StartEvent"},
                {"$ID": split, "$Type": "Microflows$ExclusiveSplit", "Caption": "Reserved?",
                 "SplitCondition": {"Expression": "$Reserved"}},
                {"$ID": _id(), "$Type": "Microflows$Annotation", "Caption": "Blocks release on shortage"},
            ]},
            "Flows": [3, {"OriginPointer": start, "DestinationPointer": act},
                      {"OriginPointer": act, "DestinationPointer": split},
                      {"OriginPointer": split, "DestinationPointer": end}],
        }),
        (enum_id, mod_id, "Documents", {
            "$ID": enum_id, "$Type": "Enumerations$Enumeration", "Name": "ENUM_WorkOrderStatus",
            "Values": [3, {"Name": "Draft", "Caption": {"Items": [3, {"Text": "Draft"}]}},
                       {"Name": "Released", "Caption": {"Items": [3, {"Text": "Released"}]}}]}),
        (_id(), ms_id, "Documents", {"$Type": "Microflows$Microflow", "Name": "MarketplaceThing"}),
    ]
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE Unit (UnitID BLOB, ContainerID BLOB, ContainmentName TEXT, Contents BLOB)")
    for uid, cid, cname, doc in units:
        con.execute("INSERT INTO Unit VALUES (?,?,?,?)", (uid, cid, cname, bson.encode(doc)))
    con.commit()
    con.close()


def test_extract_mpr(tmp_path):
    mpr = tmp_path / "App.mpr"
    _make_mpr(mpr)
    docs = {d.metadata["item"]: d for d in extract_mpr(mpr, settings=load_settings())}

    assert "Atlas_Core.MarketplaceThing" not in docs  # marketplace modules skipped by default
    wo = docs["Production.WorkOrder"].text
    assert "PlannedQty: Decimal" in wo and "Enumeration (Production.ENUM_WorkOrderStatus)" in wo
    assert "Production.WorkOrder -> Production.Line" in docs["Production.Associations"].text

    mf = docs["Production.ACT_WorkOrder_Release"]
    assert mf.metadata["folder"] == "WorkOrder"
    steps = mf.text.split("## Steps")[1]
    assert steps.index("Start") < steps.index("MicroflowCall") < steps.index("Decision") < steps.index("End")
    assert "Inventory.SUB_ReserveMaterials" in steps and "Blocks release on shortage" in mf.text

    assert "Released" in docs["Production.ENUM_WorkOrderStatus"].text
    overview = docs["Production"].text
    assert "ACT_WorkOrder_Release" in overview and "WorkOrder" in overview


def test_ingest_mpr(tmp_path):
    kdir = tmp_path / "knowledge"
    kdir.mkdir()
    _make_mpr(kdir / "App.mpr")
    s = load_settings(knowledge_dir=kdir, data_dir=tmp_path / "data")
    s.embed_backend = "hash"
    store = HybridStore(s, HashEmbedder())
    st = ingest(s, store, progress=lambda m: None)
    assert not st.failed and st.chunks >= 5
    hit = store.search("ACT_WorkOrder_Release", k=1)[0]
    assert hit.metadata["item"] == "Production.ACT_WorkOrder_Release"


# ----------------------------------------------------------------- MCP tools


def test_mcp_tools(env):
    from mxrag import mcp_server

    s, store = env
    ingest(s, store, progress=lambda m: None)
    mcp_server._state.update(settings=s, store=store)
    try:
        out = mcp_server.search_mendix_knowledge("ACT_WorkOrder_Release", top_k=3)
        assert out.startswith("[1] module: Production")
        assert "Inventory" in mcp_server.list_modules()
        full = mcp_server.get_element("Production/work_orders.md")
        assert "### Process flow" in full and "### Statuses" in full
        assert "Did you mean" in mcp_server.get_element("Production/work_order.md")
        assert "Quality/inspections.md" in mcp_server.list_elements("quality")
        assert "added" in mcp_server.reindex_knowledge() or "unchanged" in mcp_server.reindex_knowledge()
    finally:
        mcp_server._state.clear()


# ----------------------------------------------------------------- reranking


class _KeywordReranker:
    """Fake cross-encoder: passages mentioning 'FEFO' are the most relevant."""

    def __init__(self):
        self.calls = 0

    def score(self, query, passages):
        self.calls += 1
        return [10.0 if "FEFO" in p else 0.0 for p in passages]


def test_rerank_reorders_candidates(env):
    s, store = env
    ingest(s, store, progress=lambda m: None)
    store.reranker = _KeywordReranker()
    hits = store.search("how are batches picked for a reservation", k=3)
    assert "FEFO" in hits[0].text and hits[0].rerank_score == 10.0
    assert store.reranker.calls == 1
    # disabled per call → no reranker scores
    assert all(h.rerank_score is None for h in store.search("batches", k=3, rerank=False))


def test_rerank_keeps_exact_name_on_top(tmp_path):
    kdir = tmp_path / "knowledge"
    kdir.mkdir()
    _make_mpr(kdir / "App.mpr")
    (kdir / "notes.md").write_text("# Notes\nFEFO picking rules for ACT_WorkOrder_Release.\n")
    s = load_settings(knowledge_dir=kdir, data_dir=tmp_path / "data")
    s.embed_backend = "hash"
    store = HybridStore(s, HashEmbedder(), reranker=_KeywordReranker())
    ingest(s, store, progress=lambda m: None)
    hits = store.search("ACT_WorkOrder_Release", k=4)
    assert hits[0].metadata.get("item") == "Production.ACT_WorkOrder_Release"  # pinned, not reranked away
    assert any("FEFO" in h.text for h in hits)


def test_rerank_failure_falls_back(env):
    s, store = env
    ingest(s, store, progress=lambda m: None)

    class Broken:
        def score(self, q, p):
            raise RuntimeError("boom")

    store.reranker = Broken()
    assert store.search("work order", k=3)


def test_make_reranker_disabled_or_unavailable():
    from mxrag.rerank import make_reranker

    s = load_settings()
    s.rerank = False
    assert make_reranker(s) is None
    s.rerank, s.rerank_model = True, "does-not/exist"
    assert make_reranker(s) is None  # logs a warning instead of crashing
