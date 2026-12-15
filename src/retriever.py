"""
retriever.py
------------
Lightweight, zero-PyTorch document ingestion and hybrid BM25 retriever.
Designed to run with minimal memory and fast cold starts in serverless
environments (such as Vercel Functions) as well as local development.
"""

import io
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "sample_docs.txt"

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "has", "have", "how", "i", "in", "is", "it", "of", "on", "or",
    "that", "the", "this", "to", "was", "what", "when", "where", "which",
    "who", "why", "will", "with",
})

_DEFAULT_CHUNKS_CACHE: Optional[List[Dict[str, str]]] = None


def _tokenize(text: str, drop_stopwords: bool = False) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if drop_stopwords:
        meaningful = [t for t in tokens if t not in _STOPWORDS]
        return meaningful if meaningful else tokens
    return tokens


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> List[Dict[str, str]]:
    """
    Splits raw text into overlapping, paragraph-aware chunks.
    """
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: List[Dict[str, str]] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append({"text": current, "source": source})
                current = ""
            start = 0
            step = max(chunk_size - chunk_overlap, 1)
            while start < len(para):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append({"text": piece, "source": source})
                start += step
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append({"text": current, "source": source})
            overlap_tail = current[-chunk_overlap:].strip() if current and chunk_overlap > 0 else ""
            current = f"{overlap_tail}\n\n{para}".strip() if overlap_tail and len(overlap_tail) + len(para) + 2 <= chunk_size else para

    if current:
        chunks.append({"text": current, "source": source})

    return chunks


def extract_chunks_from_bytes(
    filename: str,
    raw_bytes: bytes,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> List[Dict[str, str]]:
    """
    Extracts text from uploaded PDF or plain-text files and returns chunk dicts.
    """
    ext = Path(filename).suffix.lower()
    all_chunks: List[Dict[str, str]] = []

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        for idx, page in enumerate(reader.pages, 1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                all_chunks.extend(
                    chunk_text(
                        page_text,
                        source=f"{filename} (p.{idx})",
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                )
        return all_chunks

    decoded = raw_bytes.decode("utf-8", errors="replace")
    return chunk_text(
        decoded,
        source=filename,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def load_default_chunks() -> List[Dict[str, str]]:
    """
    Loads and caches chunks from the built-in sample knowledge document.
    """
    global _DEFAULT_CHUNKS_CACHE
    if _DEFAULT_CHUNKS_CACHE is None:
        if not DEFAULT_DATA_PATH.exists():
            return []
        text = DEFAULT_DATA_PATH.read_text(encoding="utf-8")
        _DEFAULT_CHUNKS_CACHE = chunk_text(text, source="data/sample_docs.txt")
    return _DEFAULT_CHUNKS_CACHE


def bm25_retrieve(
    query: str,
    chunks: Optional[List[Dict[str, Any]]] = None,
    k: int = 3,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[Document]:
    """
    Retrieves the top-k chunks using Okapi BM25 with an exact-phrase boost.
    Chunks with zero lexical overlap are filtered out so out-of-domain queries
    can immediately fall back without wasting LLM grading calls.
    """
    corpus = chunks if chunks else load_default_chunks()
    if not corpus:
        return []

    query_tokens = _tokenize(query, drop_stopwords=True)
    if not query_tokens:
        return []

    tokenized_docs = [_tokenize(c.get("text", ""), drop_stopwords=False) for c in corpus]
    num_docs = len(tokenized_docs)
    avg_len = sum(len(d) for d in tokenized_docs) / max(num_docs, 1)

    doc_freqs: Counter[str] = Counter()
    for doc_tokens in tokenized_docs:
        doc_freqs.update(set(doc_tokens))

    phrase = " ".join(query_tokens)
    scored: List[tuple[float, Dict[str, Any]]] = []

    for chunk, doc_tokens in zip(corpus, tokenized_docs):
        if not doc_tokens:
            continue
        tf = Counter(doc_tokens)
        doc_len = len(doc_tokens)
        score = 0.0

        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs[term]
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (doc_len / max(avg_len, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / denom)

        if score > 0 and len(query_tokens) > 1 and phrase in chunk.get("text", "").lower():
            score *= 1.25

        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)

    return [
        Document(
            page_content=chunk["text"],
            metadata={
                "source": chunk.get("source", "uploaded_doc"),
                "score": round(score, 4),
            },
        )
        for score, chunk in scored[:k]
    ]
