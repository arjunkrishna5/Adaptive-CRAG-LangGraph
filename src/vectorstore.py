"""
vectorstore.py
--------------
Lightweight compatibility wrapper around src/retriever.py.
Keeps legacy imports working without requiring heavy PyTorch/ChromaDB runtime dependencies
so the application deploys cleanly within serverless size limits.
"""

from typing import Any, Dict, List, Optional
from langchain_core.documents import Document

from src.retriever import (
    DEFAULT_DATA_PATH,
    bm25_retrieve,
    chunk_text,
    extract_chunks_from_bytes,
    load_default_chunks,
)


class LightweightRetriever:
    """Minimal retriever interface compatible with LangChain `.invoke(query)`."""

    def __init__(self, chunks: Optional[List[Dict[str, Any]]] = None, k: int = 3):
        self.chunks = chunks
        self.k = k

    def invoke(self, query: str) -> List[Document]:
        return bm25_retrieve(query=query, chunks=self.chunks, k=self.k)


def get_retriever(
    k: int = 3,
    chunks: Optional[List[Dict[str, Any]]] = None,
) -> LightweightRetriever:
    """Returns a lightweight BM25 retriever over provided chunks or default sample docs."""
    return LightweightRetriever(chunks=chunks, k=k)


if __name__ == "__main__":
    default_chunks = load_default_chunks()
    print(f"[INFO] Loaded {len(default_chunks)} default chunks from {DEFAULT_DATA_PATH}")
    retriever = get_retriever(k=2)
    results = retriever.invoke("What is the memory requirement for the Nexus-X Protocol?")
    for i, doc in enumerate(results, 1):
        print(f"--- Match #{i} ({doc.metadata.get('source')}) score={doc.metadata.get('score')} ---")
        print(doc.page_content[:200])
