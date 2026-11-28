# Mendix Knowledge Bot: local RAG for the Claude app

Ask Claude about **your Mendix manufacturing application** (its modules, processes,
entities, microflows, pages, statuses and business rules) right inside the
**Claude desktop app** or **Claude Code**, using your existing Claude subscription.

The knowledge base, the vector database and the embedding model all run **on your laptop**.
Claude reaches them through a small local **MCP server** (MCP is the standard way to give
Claude extra tools). When it needs facts, Claude calls `search_mendix_knowledge` and gets
back only the few passages that match.

```
 knowledge/ (.mpr .md .pdf .docx .html ...)                       YOUR LAPTOP
      │  python -m mxrag ingest   (incremental)
      ▼
 loaders → heading-aware chunks → fastembed (CPU) → ChromaDB on disk + BM25 keyword index
                                                        ▲
                                    hybrid search (vector + keyword + exact element name)
                                                        │  top 30 candidates
                                    cross-encoder reranker (CPU) → best top-k
                                                        │
                       MCP server (mendix_mcp.py, stdio) ◄──── Claude desktop app / Claude Code
                                                                (your subscription: reasoning + answer)
```

**What leaves your laptop:** only your questions and the passages Claude retrieves while
answering them, sent to Claude like any normal chat. Your full documentation, the `.mpr` file
and the index stay local.

## 1. Setup (one time)

You need **Python 3.10+** and the **Claude desktop app** (or Claude Code).

```bash
# macOS / Linux
./scripts/setup.sh
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

The script creates `.venv`, installs the requirements, downloads two small local models once
(embeddings, ~70 MB, `BAAI/bge-small-en-v1.5`, and the reranker, ~120 MB,
`Xenova/ms-marco-MiniLM-L-12-v2`; both are kept in `data/models`), and prints your Claude config.

Activate the environment in every new terminal: `source .venv/bin/activate`
(Windows: `.\.venv\Scripts\activate`).

## 2. Add your Mendix knowledge

Put files in `knowledge/`, with one sub-folder per Mendix module. The folder name becomes
the module name:

```
knowledge/
  MyApp.mpr                    ← your Mendix project file (auto-extracted, read-only)
  Production/work_orders.md
  Quality/inspection_sop.pdf
  Maintenance/preventive_maintenance.docx
  Integration/sap_interfaces.html
```

Supported file types: `.mpr` `.md` `.txt` `.pdf` `.docx` `.html` `.csv` `.json` `.yaml`.
Files and folders whose names start with `_` or `.` are skipped.

- **`.mpr` file:** creates one document per entity (attributes, generalization, validation
  rules, event handlers), per association set, and per microflow, nanoflow or rule
  (parameters, return type, **steps in flow order**, decisions and conditions, annotations,
  called microflows). It also covers enumerations, pages, scheduled events and constants,
  plus a **module overview**. It supports MPR v1 and v2 (`mprcontents/`, Mendix 10.18+) and
  skips Marketplace modules and `System`. It works on a copy, so it's safe while Studio Pro
  is open. Filling in *Documentation* fields in Studio Pro makes the answers noticeably better.
- **Process docs:** start from `templates/module_template.md` (purpose, flow, statuses,
  rules, FAQ). This captures the business "why" that the model itself doesn't contain.
- **Other sources:** Studio Pro → *App → Generate Documentation* (HTML), SOPs, specs, interface lists.

Build the index (re-run whenever files change; only changed files are re-processed):

```bash
python -m mxrag ingest
python -m mxrag search "ACT_WorkOrder_Release"     # check what comes back, with timings
python -m mxrag search "what happens on material shortage" --no-rerank   # compare without the reranker
```

To try it first with the sample docs: `cp -r examples/knowledge/* knowledge/` and run `python -m mxrag ingest`.

## 3. Connect Claude

**Claude desktop app** (easiest):

```bash
python -m mxrag mcp-config --install
```

This adds a `mendix-knowledge` entry to `claude_desktop_config.json` and keeps a `.bak`
backup of the original. Then **fully quit and reopen** the Claude app. The tools appear
under the tools/connectors (🔨) menu in a chat.

To do it by hand instead, run `python -m mxrag mcp-config` and paste the printed JSON via
*Claude app → Settings → Developer → Edit Config*. The JSON uses absolute paths for your machine:

```json
{
  "mcpServers": {
    "mendix-knowledge": {
      "command": "C:\\Users\\you\\RAG-Test\\.venv\\Scripts\\python.exe",
      "args": ["C:\\Users\\you\\RAG-Test\\mendix_mcp.py"]
    }
  }
}
```

**Claude Code**: `python -m mxrag mcp-config` also prints the command, for example:

```bash
claude mcp add --scope user mendix-knowledge -- /path/RAG-Test/.venv/bin/python /path/RAG-Test/mendix_mcp.py
```

### Tools Claude gets

| Tool | What it does |
|---|---|
| `search_mendix_knowledge(query, module?, top_k?)` | Hybrid search, returns numbered passages with their sources |
| `get_element(name)` | Full text of one element (`Production.ACT_WorkOrder_Release`, `StockItem`) or document (`Production/work_orders.md`), with "did you mean" suggestions |
| `list_modules()` | Modules and what each contains |
| `list_elements(module, element_type?)` | For example, all microflows in `Production` |
| `reindex_knowledge(force?)` | Picks up new or changed files without leaving the chat |

Then just ask in Claude:
- *What are the statuses of a work order and which microflow sets each one?*
- *What happens when materials are short during release? Walk me through the microflow.*
- *List all entities in the Quality module and how they relate.*
- *Where is `Inventory.SUB_ReserveMaterials` called from?*

**Tip:** create a Claude **Project** for the app and add a custom instruction like
*"Always use the mendix-knowledge tools to answer questions about our Mendix app."*

## Configuration

Copy `.env.example` to `.env`. Every setting is optional, and relative paths are resolved
against the project folder.

| Variable | Default | Notes |
|---|---|---|
| `MXRAG_KNOWLEDGE_DIR` | `knowledge` | Can point at your Mendix project folder directly |
| `MXRAG_FASTEMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Use `intfloat/multilingual-e5-large` for mixed-language docs. The index rebuilds automatically on the next ingest. |
| `MXRAG_TOP_K` | `6` | Default passages per search |
| `MXRAG_BM25_WEIGHT` | `1.0` | `0` = pure vector search |
| `MXRAG_RERANK` | `true` | Cross-encoder re-scores the top `MXRAG_RERANK_CANDIDATES` (30) results. Adds ~0.1–0.4 s per search on CPU. |
| `MXRAG_RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-12-v2` | `Xenova/ms-marco-MiniLM-L-6-v2` is faster. Use `BAAI/bge-reranker-v2-m3-int8` (570 MB) for mixed-language docs. |
| `MXRAG_MPR_INCLUDE_MARKETPLACE` | `false` | Also index Marketplace modules |
| `MXRAG_MPR_SKIP_MODULES` | `System` | Comma-separated |

## Troubleshooting

- **Tools don't show up in Claude:** run `python -m mxrag doctor`, check that the paths in the
  config exist, and fully quit and reopen the Claude app (on Windows, also from the system tray).
  Claude app logs: macOS `~/Library/Logs/Claude/mcp*.log`, Windows `%APPDATA%\Claude\logs\`.
- **First search is slow or times out:** the models weren't downloaded yet. Run
  `python -m mxrag ingest` (or `doctor`) once from a terminal. If the reranker can't load,
  search still works and just skips reranking (a warning appears in the Claude MCP log).
- **Claude answers without searching:** ask it to "use the mendix-knowledge tools", or use the
  Project tip above.

## Optional: fully offline chat (no Claude)

If you ever need answers with no internet at all, install [Ollama](https://ollama.com), run
`ollama pull llama3.1:8b`, then use `streamlit run app.py` (web UI) or `python -m mxrag chat`.
These use the same local index. Answer quality depends on what your laptop can run.

## Privacy

- At runtime, only Claude (via the app you already use) and, optionally, local Ollama are
  involved. Chroma telemetry is off. The embedding model downloads once from Hugging Face.
- `knowledge/` and `data/` are in `.gitignore`, so your app's internals are never committed.

## Project layout

```
mendix_mcp.py        MCP server launcher (what Claude runs)
app.py               optional Streamlit chat UI (Ollama)
mxrag/
  mcp_server.py      MCP tools: search / get_element / list_modules / list_elements / reindex
  config.py          settings (env / .env)
  loaders.py         file → Document (md, pdf, docx, html, csv, json, yaml, mpr)
  mendix_mpr.py      Mendix .mpr model extractor
  chunking.py        heading-aware chunking with module/section breadcrumbs
  embeddings.py      fastembed (default) / Ollama embeddings
  rerank.py          cross-encoder reranker (fastembed)
  store.py           ChromaDB + BM25 hybrid search
  ingest.py          incremental indexing
  cli.py             doctor / ingest / search / mcp / mcp-config / ask / chat / stats
  llm.py, rag.py     optional local-LLM answering (Ollama)
templates/           documentation template for a module/process
examples/knowledge/  sample manufacturing docs (Production, Quality, Inventory)
tests/               pytest suite (offline, includes a synthetic .mpr and the MCP tools)
```

Run the tests with `pytest -q`.
