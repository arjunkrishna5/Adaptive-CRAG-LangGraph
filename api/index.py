"""
api/index.py
------------
Stateless FastAPI backend for Adaptive Corrective RAG (CRAG),
compatible with both local development (`uvicorn api.index:app`)
and Vercel Python Serverless Functions.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")

from src.evaluators import DEFAULT_GROQ_MODEL, SUPPORTED_GROQ_MODELS  # noqa: E402
from src.graph import crag_app  # noqa: E402
from src.retriever import extract_chunks_from_bytes, load_default_chunks  # noqa: E402
from src.state import GraphState  # noqa: E402

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit for uploaded documents
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json", ".py"}

app = FastAPI(
    title="Adaptive CRAG API",
    description="Stateless LangGraph + Groq Adaptive Corrective RAG backend.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChunkPayload(BaseModel):
    text: str
    source: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    chunks: Optional[List[ChunkPayload]] = None
    model_name: Optional[str] = None
    strict_verify: bool = True


def _is_key_configured(env_name: str, placeholder_prefix: str) -> bool:
    val = os.getenv(env_name, "").strip()
    return bool(val and not val.startswith(placeholder_prefix))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Reports active LLM/search readiness without exposing secrets."""
    groq_ok = _is_key_configured("GROQ_API_KEY", "gsk_your_")
    openai_ok = _is_key_configured("OPENAI_API_KEY", "sk-your_")
    tavily_ok = _is_key_configured("TAVILY_API_KEY", "tvly-your_")

    return {
        "status": "ok" if (groq_ok or openai_ok) else "missing_api_key",
        "groq_configured": groq_ok,
        "openai_configured": openai_ok,
        "search_provider": "Tavily Search" if tavily_ok else "DuckDuckGo Fallback",
        "default_model": DEFAULT_GROQ_MODEL,
        "supported_models": SUPPORTED_GROQ_MODELS,
        "default_chunks_count": len(load_default_chunks()),
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Parses an uploaded PDF or text document into portable chunks for stateless CRAG."""
    filename = file.filename or "uploaded.txt"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File exceeds 10 MB limit.")

    try:
        chunks = extract_chunks_from_bytes(filename=filename, raw_bytes=raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to parse '{filename}': {exc}")

    if not chunks:
        raise HTTPException(
            status_code=422,
            detail=f"No readable text could be extracted from '{filename}'.",
        )

    return {
        "filename": filename,
        "num_chunks": len(chunks),
        "preview": chunks[0]["text"][:220],
        "chunks": chunks,
    }


@app.post("/api/ask")
def ask_question(payload: AskRequest) -> Dict[str, Any]:
    """Runs the Adaptive CRAG LangGraph workflow and returns answer + step trace."""
    if not (_is_key_configured("GROQ_API_KEY", "gsk_your_") or _is_key_configured("OPENAI_API_KEY", "sk-your_")):
        raise HTTPException(
            status_code=503,
            detail="No GROQ_API_KEY or OPENAI_API_KEY configured on the server.",
        )

    chosen_model = (payload.model_name or DEFAULT_GROQ_MODEL).strip()
    candidate_chunks = (
        [c.model_dump() for c in payload.chunks] if payload.chunks else []
    )

    initial_state: GraphState = {
        "question": payload.question.strip(),
        "original_question": payload.question.strip(),
        "generation": "",
        "web_search_needed": False,
        "documents": [],
        "candidate_chunks": candidate_chunks,
        "retry_count": 0,
        "groq_calls": 0,
        "model_name": chosen_model,
        "strict_verify": payload.strict_verify,
        "verification_route": "end",
        "verification_reason": "",
        "grading_reason": "",
    }

    steps: List[Dict[str, str]] = []
    final_state: Dict[str, Any] = dict(initial_state)
    start_time = time.perf_counter()
    used_web_search = False

    try:
        for output in crag_app.stream(initial_state):
            for node_name, node_state in output.items():
                final_state.update(node_state)

                if node_name == "retrieve":
                    docs = node_state.get("documents", [])
                    steps.append({
                        "node": "retrieve",
                        "label": "Retrieve Local Context",
                        "detail": f"BM25 matched {len(docs)} candidate chunk(s) (0 LLM calls).",
                    })
                elif node_name == "grade_documents":
                    docs = node_state.get("documents", [])
                    web_needed = node_state.get("web_search_needed", False)
                    reason = node_state.get("grading_reason", "")
                    steps.append({
                        "node": "grade_documents",
                        "label": "Grade Document Relevance",
                        "detail": f"Kept {len(docs)} chunk(s). Web fallback: {web_needed}. {reason}".strip(),
                    })
                elif node_name == "transform_query":
                    rewritten = node_state.get("question", "")
                    steps.append({
                        "node": "transform_query",
                        "label": "Rewrite Search Query",
                        "detail": f'Optimized query: "{rewritten}"',
                    })
                elif node_name == "web_search":
                    used_web_search = True
                    docs = node_state.get("documents", [])
                    src = docs[-1].metadata.get("source", "Web Search") if docs else "Web Search"
                    steps.append({
                        "node": "web_search",
                        "label": "Live Web Search Fallback",
                        "detail": f"Fetched live external results via {src}.",
                    })
                elif node_name == "generate":
                    attempt = node_state.get("retry_count", 1)
                    steps.append({
                        "node": "generate",
                        "label": f"Synthesize Answer (Pass #{attempt})",
                        "detail": "Generated grounded response from curated context.",
                    })
                elif node_name == "verify_generation":
                    route = node_state.get("verification_route", "end")
                    reason = node_state.get("verification_reason", "")
                    steps.append({
                        "node": "verify_generation",
                        "label": "Self-Check & Hallucination Guard",
                        "detail": f"Route -> {route}. {reason}".strip(),
                    })
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CRAG execution failed: {exc}")

    elapsed_ms = round((time.perf_counter() - start_time) * 1000)
    sources = [
        {
            "source": doc.metadata.get("source", "Context"),
            "score": doc.metadata.get("score"),
            "content": doc.page_content,
        }
        for doc in final_state.get("documents", [])
    ]

    return {
        "answer": final_state.get("generation", ""),
        "steps": steps,
        "used_web_search": used_web_search,
        "groq_calls": final_state.get("groq_calls", 0),
        "retry_count": final_state.get("retry_count", 1),
        "model_name": chosen_model,
        "latency_ms": elapsed_ms,
        "sources": sources,
    }
