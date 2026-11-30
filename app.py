import os
import tempfile
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

from src.exporter import (
    extract_structured_brief,
    format_brief_as_json,
    format_brief_as_markdown,
)
from src.ingest import chunk_documents
from src.rag import build_vectorstore, query_documents, resolve_api_key

load_dotenv()

st.set_page_config(
    page_title="DocumentIQ — RAG & Workflow Assistant",
    page_icon="📄",
    layout="wide",
)


def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "chunks": [],
        "vectorstore": None,
        "indexed_files": [],
        "qa_history": [],
        "structured_brief": None,
        "chroma_dir": tempfile.mkdtemp(prefix="documentiq_chroma_"),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_combined_context(max_chars: int = 12000) -> str:
    """Combine chunk texts up to a safe character budget for structured extraction."""
    parts: List[str] = []
    total = 0
    for doc in st.session_state.chunks:
        src = doc.metadata.get("source", "unknown")
        idx = doc.metadata.get("chunk_index", "?")
        block = f"[{src} | Chunk {idx}]\n{doc.page_content}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n---\n\n".join(parts)


init_session_state()

st.title("DocumentIQ")
st.caption("Modular RAG Document Q&A & Structured Action Workflow Prototype")

with st.sidebar:
    st.header("Configuration")
    env_key = os.getenv("OPENAI_API_KEY", "")
    default_key_input = "" if env_key in ("", "your_openai_api_key_here") else env_key
    api_key_input = st.text_input(
        "OpenAI API Key",
        value=default_key_input,
        type="password",
        help="Loaded from OPENAI_API_KEY in .env or entered here for this session.",
    )

    model_name = st.selectbox(
        "Generation Model",
        options=["gpt-4o-mini", "gpt-4o"],
        index=0,
    )

    st.subheader("Chunking Settings")
    chunk_size = st.slider("Chunk Size (chars)", min_value=300, max_value=2500, value=1000, step=100)
    chunk_overlap = st.slider("Chunk Overlap (chars)", min_value=0, max_value=600, value=200, step=50)

    st.divider()
    st.subheader("1. Upload & Index")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if st.button("Process & Index Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one .pdf or .txt file first.")
        else:
            try:
                active_key = resolve_api_key(api_key_input)
                with st.spinner("Extracting text and chunking documents..."):
                    chunks = chunk_documents(
                        uploaded_files=uploaded_files,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                if not chunks:
                    st.error("No readable text could be extracted from the uploaded files.")
                else:
                    collection_name = f"doc_iq_{abs(hash(tuple(f.name for f in uploaded_files))) % 100000}"
                    with st.spinner("Embedding chunks into ChromaDB..."):
                        vs = build_vectorstore(
                            chunks=chunks,
                            api_key=active_key,
                            persist_directory=st.session_state.chroma_dir,
                            collection_name=collection_name,
                        )
                    st.session_state.chunks = chunks
                    st.session_state.vectorstore = vs
                    st.session_state.indexed_files = [f.name for f in uploaded_files]
                    st.session_state.structured_brief = None
                    st.success(f"Indexed {len(chunks)} chunks across {len(uploaded_files)} file(s).")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    st.divider()
    st.subheader("Workspace Status")
    st.write(f"**Indexed Files:** {len(st.session_state.indexed_files)}")
    if st.session_state.indexed_files:
        for fname in st.session_state.indexed_files:
            st.markdown(f"- {fname}")
    st.write(f"**Total Chunks:** {len(st.session_state.chunks)}")

if not st.session_state.vectorstore:
    st.info(
        "Upload one or more .pdf or .txt files in the sidebar, add your OpenAI API key if not set in .env, "
        "and click **Process & Index Documents** to start asking questions or generating structured briefs."
    )
else:
    tab_qa, tab_brief = st.tabs(["💬 Document Q&A", "📋 Structured Workflow Brief"])

    with tab_qa:
        st.subheader("Ask Questions About Your Documents")
        top_k = st.slider("Retrieved Chunks (top-k)", min_value=1, max_value=8, value=4)
        question = st.text_input(
            "Your question",
            placeholder="e.g., What are the key terms, deliverables, or requirements mentioned?",
        )

        if st.button("Ask DocumentIQ", type="primary"):
            try:
                active_key = resolve_api_key(api_key_input)
                with st.spinner("Retrieving relevant chunks and generating answer..."):
                    answer, sources = query_documents(
                        vectorstore=st.session_state.vectorstore,
                        question=question,
                        api_key=active_key,
                        k=top_k,
                        model_name=model_name,
                    )
                st.session_state.qa_history.insert(
                    0,
                    {"question": question.strip(), "answer": answer, "sources": sources},
                )
            except Exception as exc:
                st.error(f"Q&A error: {exc}")

        for item in st.session_state.qa_history:
            st.markdown(f"### Q: {item['question']}")
            st.write(item["answer"])
            if item["sources"]:
                with st.expander(f"View Retrieved Sources ({len(item['sources'])})"):
                    for s in item["sources"]:
                        st.markdown(
                            f"**{s['source']}** (Chunk {s['chunk_index']}): {s['snippet']}..."
                        )
            st.divider()

    with tab_brief:
        st.subheader("Structured Action Extraction & Export")
        st.write(
            "Synthesize an executive summary, key findings, and prioritized action items from your ingested documents, "
            "then download as Markdown or JSON."
        )

        if st.button("Generate Structured Brief", type="primary"):
            try:
                active_key = resolve_api_key(api_key_input)
                context_payload = get_combined_context()
                with st.spinner("Extracting structured summary, findings, and action items..."):
                    brief = extract_structured_brief(
                        context_text=context_payload,
                        api_key=active_key,
                        model_name=model_name,
                    )
                st.session_state.structured_brief = brief
            except Exception as exc:
                st.error(f"Brief generation error: {exc}")

        brief_data = st.session_state.structured_brief
        if brief_data:
            st.markdown("### Executive Summary")
            st.write(brief_data.get("executive_summary", ""))

            st.markdown("### Key Findings")
            findings = brief_data.get("key_findings") or []
            if findings:
                for f_item in findings:
                    st.markdown(f"- {f_item}")
            else:
                st.write("No key findings extracted.")

            st.markdown("### Action Items")
            actions = brief_data.get("action_items") or []
            if actions:
                st.table(actions)
            else:
                st.write("No action items extracted.")

            md_export = format_brief_as_markdown(brief_data)
            json_export = format_brief_as_json(brief_data)

            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="Download Brief (.md)",
                    data=md_export,
                    file_name="documentiq_brief.md",
                    mime="text/markdown",
                )
            with col2:
                st.download_button(
                    label="Download Brief (.json)",
                    data=json_export,
                    file_name="documentiq_brief.json",
                    mime="application/json",
                )
