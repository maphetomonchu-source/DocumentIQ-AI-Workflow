# DocumentIQ

A modular Retrieval-Augmented Generation (RAG) and structured workflow prototype built with Python, Streamlit, LangChain, and ChromaDB. DocumentIQ turns uploaded PDF and TXT documents into grounded Q&A responses with source citations and structured action briefs exportable as Markdown or JSON.

## Why This Project Exists

Teams regularly handle dense operational documents—such as SOPs, policies, quotes, reports, and resumes—where manual reading slows down decisions and follow-ups. DocumentIQ demonstrates how to:

- Ingest multi-file documents into traceable chunks with source and chunk metadata.
- Retrieve relevant context from a vector store rather than relying on ungrounded model recall.
- Convert unstructured document insights into structured summaries, findings, and prioritized action items for downstream workflows.

## Architecture

- \pp.py\: Streamlit UI, session state, Q&A view, and brief export controls.
- \src/ingest.py\: PDF/TXT text extraction and overlapping chunking with \source\ and \chunk_index\ metadata.
- \src/rag.py\: API key resolution, ChromaDB indexing, retrieval, and grounded Q&A.
- \src/exporter.py\: Structured brief schema, extraction, and Markdown/JSON formatters.
- \.env.example\: Template for environment variables (no secrets committed).

## Setup & Run

1. Create and activate a virtual environment (\python -m venv venv\ and \.\venv\Scripts\Activate.ps1\).
2. Install dependencies (\streamlit langchain-core langchain-text-splitters langchain-openai langchain-community chromadb pypdf python-dotenv\).
3. Copy \.env.example\ to \.env\ and set \OPENAI_API_KEY\ (or enter it in the sidebar).
4. Run \streamlit run app.py\.
