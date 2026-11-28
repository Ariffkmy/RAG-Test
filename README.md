# Mendix Knowledge Bot – local RAG chatbot

A chatbot that answers questions about **your Mendix manufacturing application**:
its modules, processes, entities, microflows, pages, statuses and business rules.
It runs **entirely on your laptop**. The LLM, the embeddings and the vector database
are all local, so nothing is sent to a cloud service.

```
 knowledge/  ──►  loaders  ──►  heading-aware   ──►  Ollama embeddings  ──►  ChromaDB (on disk, HNSW)
 (.md .pdf .docx           chunks + module                                  + BM25 keyword index
  .html .mpr ...)          breadcrumbs                                             │
                                                                                   ▼
 question ──► (rewrite follow-ups) ──► hybrid search (vector + keyword + exact-name) ──► top-k passages
                                                                                   │
                                     local LLM via Ollama (streamed, cites [1][2]) ◄┘
```

| Part | Choice | Why |
|---|---|---|
| Vector DB | **ChromaDB** `PersistentClient` in `./data/chroma` | Runs inside the app (no server, no cloud). HNSW search takes milliseconds. |
| Keyword search | **BM25** (in memory) | Exact Mendix names like `ACT_WorkOrder_Release` or `Inventory.StockItem`. Identifiers are also split on `_`, `.` and camelCase. |
| Fusion | Reciprocal Rank Fusion plus an exact-element-name boost | Combines meaning-based and name-based matches. |
| Embeddings | `nomic-embed-text` via **Ollama** | Small and fast, works on CPU. |
| LLM | `llama3.1:8b` via **Ollama** (configurable) | Streams the answer token by token. |
| UI | **Streamlit** chat, plus a terminal CLI | |

Retrieval typically takes **5–30 ms** on a laptop. Most of the answer time is the
LLM generating text. With `keep_alive`, the model stays loaded, so the first token
arrives quickly.

---

## 1. Setup (one time)

1. Install **Python 3.10+** and **Ollama** (https://ollama.com/download).
2. Run the setup script:
   - macOS/Linux: `./scripts/setup.sh`
   - Windows: `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1`

   It creates `.venv`, installs the requirements and pulls the two models.

Choosing models by laptop RAM (set them in `.env`):

| RAM | `MXRAG_LLM_MODEL` |
|---|---|
| 8 GB | `llama3.2:3b` or `qwen2.5:3b` |
| 16 GB | `llama3.1:8b` (default) or `qwen2.5:7b` |
| 32 GB+ / GPU | `qwen2.5:14b`, `mistral-small` |

Use a model **without** a "thinking" mode for the fastest replies.

Check that everything is wired up:

```bash
python -m mxrag doctor
```

## 2. Add your Mendix knowledge

Put files in `knowledge/`. Use **one sub-folder per Mendix module**, because the
folder name becomes the module filter:

```
knowledge/
  MyApp.mpr                    ← optional: your Mendix project file (auto-extracted)
  Production/work_orders.md
  Quality/inspection_sop.pdf
  Maintenance/preventive_maintenance.docx
  Integration/sap_interfaces.html
  General/glossary.md
```

Supported file types: `.md` `.txt` `.pdf` `.docx` `.html` `.csv` `.json` `.yaml` `.mpr`.
Files and folders whose names start with `_` or `.` are ignored.

**Ways to feed it, from most to least useful:**

1. **Your `.mpr` file** (copy it, or point `MXRAG_KNOWLEDGE_DIR` at a folder that contains it).
   The extractor reads the model **read-only** and creates one searchable document for each:
   - entity: attributes and types, generalization, validation rules, event handlers
   - association: parent → child, type, owner
   - microflow, nanoflow or rule: parameters, return type, **steps in flow order**,
     decisions with conditions, annotations, called microflows and used entities/pages
   - enumeration (values), page, scheduled event, constant, and so on (generic rendering)
   - **module overview** that lists everything in the module

   It supports MPR v1 and v2 (Mendix 10.18+ `mprcontents/`). Marketplace modules and
   `System` are skipped by default. The extractor never writes to your project.
   > The .mpr format is not an official public API, so the extractor is defensive. Elements it
   > doesn't recognise are still indexed by name, documentation and references. Fill in the
   > *Documentation* fields in Studio Pro to make answers much better.
2. **Process documentation** written with `templates/module_template.md`. Copy it to
   `knowledge/<Module>/<topic>.md`. Business context such as *why*, *who* and *which status
   means what* is exactly what the model can't hold.
3. **Studio Pro → App → Generate Documentation** (HTML export), SOPs, functional specs (PDF/Word),
   interface lists (CSV).

Then build the index:

```bash
python -m mxrag ingest          # incremental: only new/changed files are re-embedded
python -m mxrag ingest --force  # rebuild from scratch
```

To try it first with the sample manufacturing docs:
`python -m mxrag --knowledge-dir examples/knowledge --data-dir data-demo ingest`
(use the same two flags for `chat`).

## 3. Chat

**Web UI**

```bash
streamlit run app.py            # opens http://localhost:8501
```

The UI has a module filter, a setting for the number of passages, a source list for
each answer, retrieval timings and a **Re-index** button.

**Terminal**

```bash
python -m mxrag chat                    # /module Production   /module all   /reset   /quit
python -m mxrag ask "Which microflow releases a work order and what does it check?"
python -m mxrag search "ACT_WorkOrder_Release"     # retrieval only, shows ranks and ms
```

Example questions:
- *What are the statuses of a work order and which microflow sets each one?*
- *What happens when materials are short during release?*
- *Which entities are in the Quality module?*
- *Where is `Inventory.SUB_ReserveMaterials` called from?*
- *What does the scheduled event SE_SAP_StockSync do?*

## Configuration

Copy `.env.example` to `.env`. Every setting is optional. These are the useful ones:

| Variable | Default | Notes |
|---|---|---|
| `MXRAG_LLM_MODEL` | `llama3.1:8b` | Any Ollama chat model |
| `MXRAG_EMBED_MODEL` | `nomic-embed-text` | Run `ingest --force` after changing it. For models other than nomic, clear the two `*_PREFIX` vars. |
| `MXRAG_TOP_K` | `6` | Passages per answer |
| `MXRAG_BM25_WEIGHT` | `1.0` | `0` = pure vector search |
| `MXRAG_CONDENSE_QUESTION` | `true` | Rewrites follow-up questions so retrieval works. Set `false` to save ~1 s per follow-up. |
| `MXRAG_MPR_INCLUDE_MARKETPLACE` | `false` | Also index Marketplace modules |
| `MXRAG_MPR_SKIP_MODULES` | `System` | Comma-separated module names to skip |

## Privacy

- Only `localhost` (Ollama) is contacted at runtime. Chroma telemetry is disabled.
- `knowledge/` and `data/` are in `.gitignore`, so your app's internals are never committed.

## Project layout

```
app.py               Streamlit chat UI
mxrag/
  config.py          settings (env / .env)
  loaders.py         file → Document (md, pdf, docx, html, csv, json, yaml, mpr)
  mendix_mpr.py      Mendix .mpr model extractor
  chunking.py        heading-aware chunking with module/section breadcrumbs
  embeddings.py      Ollama embeddings
  store.py           ChromaDB + BM25 hybrid search
  ingest.py          incremental indexing
  llm.py             Ollama streaming chat client
  rag.py             prompts, retrieval, answer generation
  cli.py             doctor / ingest / search / ask / chat / stats
templates/           documentation template for a module/process
examples/knowledge/  sample manufacturing docs (Production, Quality, Inventory)
tests/               pytest suite (runs offline, includes a synthetic .mpr)
```

Run the tests with `pytest -q`. They need neither Ollama nor network access.
