import os
from typing import Any, Dict, List, Tuple
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

DEFAULT_PERSIST_DIR = "chroma_db"
DEFAULT_COLLECTION_NAME = "documentiq_chunks"


def resolve_api_key(api_key: str | None = None) -> str:
    """Use an explicitly supplied API key or fall back to OPENAI_API_KEY in the environment."""
    resolved = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
    if not resolved or resolved == "your_openai_api_key_here":
        raise ValueError(
            "Missing OpenAI API key. Enter your key in the sidebar or set OPENAI_API_KEY in .env."
        )
    return resolved


def build_vectorstore(
    chunks: List[Document],
    api_key: str | None = None,
    persist_directory: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Embed document chunks and persist them in ChromaDB."""
    if not chunks:
        raise ValueError("Cannot build vector index from empty document chunks.")

    key = resolve_api_key(api_key)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=key)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    return vectorstore


def query_documents(
    vectorstore: Chroma,
    question: str,
    api_key: str | None = None,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
) -> Tuple[str, List[Dict[str, Any]]]:
    """Retrieve matching chunks from ChromaDB and generate a grounded answer."""
    cleaned_q = (question or "").strip()
    if not cleaned_q:
        raise ValueError("Please enter a question about your uploaded documents.")

    key = resolve_api_key(api_key)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(cleaned_q)

    context_blocks: List[str] = []
    sources: List[Dict[str, Any]] = []
    for i, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "unknown")
        idx = doc.metadata.get("chunk_index", "?")
        context_blocks.append(f"[Source {i}: {src} | Chunk {idx}]\n{doc.page_content}")
        sources.append(
            {
                "source": src,
                "chunk_index": idx,
                "snippet": doc.page_content[:240].strip(),
            }
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are DocumentIQ, a precise document assistant. Answer ONLY using the "
                "provided context excerpts. If the answer is not clearly supported by the "
                "context, say you cannot find that in the uploaded documents. Cite source names "
                "and chunk numbers where helpful.",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion:\n{question}",
            ),
        ]
    )

    llm = ChatOpenAI(model=model_name, temperature=0.1, api_key=key)
    chain = prompt | llm
    response = chain.invoke({"context": "\n\n---\n\n".join(context_blocks), "question": cleaned_q})
    answer_text = response.content if isinstance(response.content, str) else str(response.content)
    return answer_text, sources
