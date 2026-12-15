"""
nodes.py
--------
Defines the functional action nodes for the Adaptive Corrective RAG (CRAG) workflow:
1. retrieve: Fetches top-k chunks via lightweight BM25 (0 LLM calls).
2. grade_documents: Batch-evaluates retrieved chunks in 1 LLM call (0 calls if empty).
3. transform_query: Rewrites queries into search-engine keywords.
4. web_search: Queries Tavily Search API with automatic DuckDuckGo fallback.
5. generate: Synthesizes grounded answers and persists retry_count.
6. verify_generation: Combined hallucination + relevance check in 1 LLM call.
"""

import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.edges import MAX_RETRIES
from src.evaluators import (
    get_judge_llm,
    grade_documents_batch,
    verify_generation_combined,
)
from src.retriever import bm25_retrieve
from src.state import GraphState

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ============================================================================
# 1. Retrieve Node
# ============================================================================

def retrieve(state: GraphState) -> Dict[str, Any]:
    """Retrieves top-k candidate chunks locally using BM25 (0 LLM calls)."""
    question = state["question"]
    original_question = state.get("original_question") or question
    candidate_chunks = state.get("candidate_chunks")

    documents = bm25_retrieve(query=question, chunks=candidate_chunks, k=3)
    return {
        "documents": documents,
        "question": question,
        "original_question": original_question,
        "groq_calls": state.get("groq_calls", 0),
    }


# ============================================================================
# 2. Grade Documents Node (Batched into 1 LLM call)
# ============================================================================

def grade_documents(state: GraphState) -> Dict[str, Any]:
    """Batch-grades retrieved chunks in a single LLM call (or 0 calls if none matched)."""
    question = state.get("original_question") or state["question"]
    documents = state.get("documents", [])
    groq_calls = state.get("groq_calls", 0)
    model_name = state.get("model_name")

    if not documents:
        return {
            "documents": [],
            "web_search_needed": True,
            "grading_reason": "No matching local chunks found; routing to web search.",
            "groq_calls": groq_calls,
        }

    filtered_docs: List[Document] = []
    reason = ""

    try:
        batch_result = grade_documents_batch(
            question=question,
            documents=documents,
            model_name=model_name,
        )
        groq_calls += 1
        valid_indices = {
            idx for idx in batch_result.relevant_indices if 1 <= idx <= len(documents)
        }
        filtered_docs = [
            doc for idx, doc in enumerate(documents, 1) if idx in valid_indices
        ]
        reason = batch_result.reasoning or (
            f"Kept {len(filtered_docs)} of {len(documents)} local chunks."
        )
    except Exception as exc:
        filtered_docs = list(documents)
        reason = f"Fallback kept retrieved chunks ({exc})."

    web_search_needed = len(filtered_docs) == 0
    return {
        "documents": filtered_docs,
        "web_search_needed": web_search_needed,
        "grading_reason": reason,
        "groq_calls": groq_calls,
    }


# ============================================================================
# 3. Transform Query Node
# ============================================================================

def transform_query(state: GraphState) -> Dict[str, Any]:
    """Rewrites the user question into a concise web-search query."""
    question = state.get("original_question") or state["question"]
    groq_calls = state.get("groq_calls", 0)
    model_name = state.get("model_name")

    llm = get_judge_llm(temperature=0, model_name=model_name)
    system_prompt = (
        "You are an expert search query optimizer.\n"
        "Convert the user's question into a concise, keyword-rich web search query.\n"
        "Output ONLY the revised query string with no explanation or quotes."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "Question: {question}\n\nOptimized Search Query:"),
        ]
    )

    try:
        better_query = (prompt | llm | StrOutputParser()).invoke({"question": question}).strip()
        better_query = better_query.strip('"\'')
        groq_calls += 1
    except Exception:
        better_query = question

    return {"question": better_query or question, "groq_calls": groq_calls}


# ============================================================================
# 4. Web Search Node (Direct Tavily -> DuckDuckGo fallback)
# ============================================================================

def web_search(state: GraphState) -> Dict[str, Any]:
    """Executes live web search using Tavily with automatic DuckDuckGo fallback."""
    query = state["question"]
    documents = list(state.get("documents", []))
    tavily_api_key = os.getenv("TAVILY_API_KEY", "").strip()

    snippets: List[str] = []
    provider = "DuckDuckGo"

    if tavily_api_key and not tavily_api_key.startswith("tvly-your_"):
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=tavily_api_key)
            resp = client.search(query=query, max_results=3)
            for item in resp.get("results", []):
                title = item.get("title", "")
                url = item.get("url", "")
                content = item.get("content", "")
                if content:
                    snippets.append(f"**{title}** ({url})\n{content}")
            if snippets:
                provider = "Tavily"
        except Exception:
            snippets = []

    if not snippets:
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                for item in ddgs.text(query, max_results=3):
                    title = item.get("title", "")
                    href = item.get("href", "")
                    body = item.get("body", "")
                    if body:
                        snippets.append(f"**{title}** ({href})\n{body}")
        except Exception as exc:
            snippets.append(f"External web search returned no results ({exc}).")

    web_doc = Document(
        page_content="\n\n".join(snippets),
        metadata={"source": f"Web Search ({provider})"},
    )
    documents.append(web_doc)
    return {"documents": documents, "web_search_needed": False}


# ============================================================================
# 5. Generate Node
# ============================================================================

def generate(state: GraphState) -> Dict[str, Any]:
    """Synthesizes a grounded answer and persists retry_count in GraphState."""
    question = state.get("original_question") or state["question"]
    documents = state.get("documents", [])
    retry_count = state.get("retry_count", 0) + 1
    groq_calls = state.get("groq_calls", 0)
    model_name = state.get("model_name")

    context_str = "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'context')}]\n{doc.page_content}"
        for doc in documents
    )

    llm = get_judge_llm(temperature=0, model_name=model_name)
    system_prompt = (
        "You are an expert, strictly factual assistant.\n"
        "Use ONLY the retrieved context below to answer the user's question.\n"
        "If the context does not contain the answer, clearly state that you do not have enough information.\n"
        "Cite key details accurately and keep the answer clear and concise.\n\n"
        "Context:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "Question: {question}\n\nAnswer:"),
        ]
    )

    try:
        generation = (prompt | llm | StrOutputParser()).invoke(
            {"context": context_str, "question": question}
        )
        groq_calls += 1
    except Exception as exc:
        generation = f"Generation failed due to error: {exc}"

    return {
        "generation": generation,
        "retry_count": retry_count,
        "groq_calls": groq_calls,
    }


# ============================================================================
# 6. Verify Generation Node (Combined Hallucination + Relevance Check)
# ============================================================================

def verify_generation(state: GraphState) -> Dict[str, Any]:
    """Checks factual grounding and question alignment in 1 LLM call."""
    groq_calls = state.get("groq_calls", 0)
    retry_count = state.get("retry_count", 1)

    if not state.get("strict_verify", True):
        return {
            "verification_route": "end",
            "verification_reason": "Skipped (Fast Mode enabled).",
            "groq_calls": groq_calls,
        }

    if retry_count >= MAX_RETRIES:
        return {
            "verification_route": "end",
            "verification_reason": f"Circuit breaker reached ({MAX_RETRIES} attempts).",
            "groq_calls": groq_calls,
        }

    question = state.get("original_question") or state["question"]
    documents = state.get("documents", [])
    generation = state.get("generation", "")
    model_name = state.get("model_name")
    context_str = "\n\n".join(doc.page_content for doc in documents)

    try:
        verdict = verify_generation_combined(
            question=question,
            documents_text=context_str,
            generation=generation,
            model_name=model_name,
        )
        groq_calls += 1
    except Exception as exc:
        return {
            "verification_route": "end",
            "verification_reason": f"Verification fallback passed ({exc}).",
            "groq_calls": groq_calls,
        }

    is_grounded = verdict.is_grounded.lower() == "yes"
    answers_question = verdict.answers_question.lower() == "yes"

    if not is_grounded:
        return {
            "verification_route": "generate",
            "verification_reason": f"Ungrounded claim detected: {verdict.brief_reason}",
            "groq_calls": groq_calls,
        }

    if not answers_question:
        return {
            "verification_route": "transform_query",
            "verification_reason": f"Answer missed query intent: {verdict.brief_reason}",
            "groq_calls": groq_calls,
        }

    return {
        "verification_route": "end",
        "verification_reason": verdict.brief_reason or "Grounded in context and directly answers the question.",
        "groq_calls": groq_calls,
    }
