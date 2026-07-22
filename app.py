"""DocuMind (lean) — Streamlit frontend for the simplified, fast-loading RAG chain."""
from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import streamlit as st

from rag_chain import config, ingest
from rag_chain.chain import ask_stream, get_sources
from rag_chain.retrieval import invalidate as invalidate_bm25
from rag_chain.store import add_documents, collection_count, delete_by_doc_id

st.set_page_config(page_title="DocuMind (lean)", page_icon="📄", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0


@st.cache_data
def cached_registry():
    return ingest.registry()


@st.cache_data
def cached_collection_count():
    return collection_count()


def ingest_file(filename: str, raw: bytes) -> str:
    """Returns a short status string. Skips embedding entirely if this exact
    file content was already indexed (see rag_chain/ingest.py's registry)."""
    doc_id = ingest.file_hash(raw)
    if ingest.already_ingested(doc_id):
        return f"Already indexed — skipped re-embedding {filename}."

    ext = Path(filename).suffix.lower()
    dest = config.UPLOAD_DIR / f"{doc_id}{ext}"
    dest.write_bytes(raw)

    docs = ingest.load_file(dest, filename)
    for d in docs:
        d.metadata["doc_id"] = doc_id
        d.metadata["doc_name"] = filename
    chunks = ingest.split_documents(docs)

    add_documents(chunks)
    invalidate_bm25()
    ingest.mark_ingested(doc_id, filename, len(chunks))
    cached_registry.clear()
    cached_collection_count.clear()
    return f"Indexed {filename} — {len(chunks)} chunks."


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 DocuMind (lean)")
    st.caption("Hybrid RAG: (dense + BM25 → EnsembleRetriever) → format_docs → prompt → llm → StrOutputParser")
    st.caption(f"Indexed chunks: **{cached_collection_count()}**")

    st.divider()
    uploads = st.file_uploader(
        "Upload PDF / DOCX / TXT / MD",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if uploads:
        for f in uploads:
            with st.spinner(f"Ingesting {f.name}…"):
                try:
                    st.success(ingest_file(f.name, f.getvalue()))
                except Exception as e:  # noqa: BLE001
                    st.error(f"{f.name}: {e}")
        st.session_state.uploader_key += 1  # reset the uploader so it stops
        st.rerun()                          # resubmitting the same files

    st.subheader("Indexed documents")
    reg = cached_registry()
    if not reg:
        st.caption("No documents yet.")
    for doc_id, info in reg.items():
        cols = st.columns([4, 1])
        cols[0].write(f"📄 {info['filename']} ({info['chunks']} chunks)")
        if cols[1].button("🗑", key=f"del-{doc_id}"):
            delete_by_doc_id(doc_id)
            invalidate_bm25()
            ingest.remove_from_registry(doc_id)
            cached_registry.clear()
            cached_collection_count.clear()
            st.rerun()

# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
st.header("Ask your documents")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your documents…")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        if not cached_registry():
            st.warning("Upload a document first.")
        else:
            answer_box = st.empty()
            buffer = ""
            for token in ask_stream(question):
                buffer += token
                answer_box.markdown(buffer + "▌")
            answer_box.markdown(buffer)

            sources = get_sources(question)
            if sources:
                with st.expander(f"📚 Sources ({len(sources)})"):
                    for d in sources:
                        page = d.metadata.get("page")
                        loc = f"p.{page + 1}" if isinstance(page, int) else ""
                        st.caption(f"{d.metadata.get('doc_name', 'unknown')} {loc}")

    st.session_state.messages.append({"role": "assistant", "content": buffer})
