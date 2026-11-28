"""Streamlit chat UI.  Run:  streamlit run app.py"""

from __future__ import annotations

import time

import streamlit as st

from mxrag.config import load_settings
from mxrag.embeddings import embedder_label, make_embedder
from mxrag.ingest import ingest
from mxrag.llm import OllamaLLM, check_ollama
from mxrag.rerank import make_reranker
from mxrag.rag import RAGPipeline, format_source
from mxrag.store import HybridStore

st.set_page_config(page_title="Mendix Knowledge Bot", page_icon="🏭", layout="wide")


@st.cache_resource
def get_components():
    settings = load_settings()
    store = HybridStore(settings, make_embedder(settings), make_reranker(settings))
    llm = OllamaLLM(settings)
    store.warmup()
    llm.warmup()
    return settings, store, llm, RAGPipeline(settings, store, llm)


settings, store, llm, rag = get_components()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🏭 Mendix Knowledge Bot")
    ok, msg, _ = check_ollama(settings)
    (st.success if ok and msg == "OK" else st.error)(f"Ollama: {msg}")
    st.caption(f"Chat: `{settings.llm_model}` · Embeddings: `{embedder_label(settings)}`")
    st.metric("Indexed chunks", store.count())

    modules = ["All modules"] + store.modules()
    module = st.selectbox("Limit to module", modules)
    top_k = st.slider("Passages to retrieve", 2, 15, settings.top_k)
    show_sources = st.toggle("Show sources", value=True)

    st.divider()
    if st.button("🔄 Re-index knowledge folder", use_container_width=True):
        log = st.empty()
        lines: list[str] = []

        def progress(m):
            lines.append(m)
            log.code("\n".join(lines[-12:]))

        stats = ingest(settings, store, progress=progress)
        st.success(stats.summary())
        time.sleep(0.5)
        st.rerun()
    st.caption(f"Knowledge folder: `{settings.knowledge_dir.resolve()}`")
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ----------------------------------------------------------------------------- chat
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(sources: list[dict]):
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            st.markdown(f"**[{i}]** `{s['label']}` — module *{s['module']}*")
            st.caption(s["preview"])


if store.count() == 0:
    st.info("The index is empty. Put your Mendix docs (Markdown, PDF, Word, HTML, or your .mpr file) "
            "into the knowledge folder and click **Re-index** in the sidebar.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources") and show_sources:
            render_sources(m["sources"])

if question := st.chat_input("Ask about a module, process, entity, microflow…"):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        mod = None if module == "All modules" else module
        try:
            t0 = time.perf_counter()
            r, stream = rag.answer_stream(question, history, mod, top_k)
            answer = st.write_stream(stream)
            total = time.perf_counter() - t0
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()
        sources = [{"label": format_source(h), "module": h.metadata.get("module", "General"),
                    "preview": h.text[:400]} for h in r.hits]
        st.caption(f"retrieval {r.timings['retrieve_s'] * 1000:.0f} ms"
                   + (f" · query rewrite {r.timings['condense_s']:.1f}s" if r.query != question else "")
                   + f" · total {total:.1f}s")
        if show_sources:
            render_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
