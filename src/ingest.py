from io import BytesIO
from pathlib import Path
from typing import Any, List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def extract_text_from_upload(uploaded_file: Any) -> str:
    """Extract text from a Streamlit UploadedFile (.pdf or .txt)."""
    file_name = getattr(uploaded_file, "name", "document")
    suffix = Path(file_name).suffix.lower()
    raw_bytes = uploaded_file.getvalue()

    if suffix == ".txt":
        return raw_bytes.decode("utf-8", errors="replace")

    if suffix == ".pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        pages: List[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[Page {idx}]\n{page_text}")
        return "\n\n".join(pages)

    raise ValueError(f"Unsupported file type '{suffix}' for file '{file_name}'. Use PDF or TXT.")


def chunk_documents(
    uploaded_files: List[Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Extract text from uploaded files and split into overlapping LangChain chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[Document] = []
    for file_obj in uploaded_files:
        text = extract_text_from_upload(file_obj).strip()
        if not text:
            continue

        docs = splitter.create_documents(
            texts=[text],
            metadatas=[{"source": getattr(file_obj, "name", "unknown")}],
        )
        for chunk_index, doc in enumerate(docs):
            doc.metadata["chunk_index"] = chunk_index
        all_chunks.extend(docs)

    return all_chunks
