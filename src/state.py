"""
state.py
--------
Defines the central state schema (GraphState) for the Adaptive Corrective RAG (CRAG) workflow.

The GraphState acts as the shared working memory across all nodes and edges in the
LangGraph state machine. Each node receives this state, executes its dedicated logic,
and returns a dictionary of state updates.
"""

from typing import Any, Dict, List
from typing_extensions import TypedDict
from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    """
    Shared memory state across the Adaptive CRAG graph.

    Attributes:
        question: Active query (may be rewritten for web search fallback).
        original_question: Initial user query preserved for answer generation & grading.
        generation: Synthesized response from the LLM.
        web_search_needed: Whether external web search fallback is required.
        documents: Curated relevant Document chunks for context synthesis.
        candidate_chunks: Optional user-uploaded document chunks for stateless requests.
        retry_count: Number of generation passes completed (circuit-breaker guard).
        groq_calls: Total LLM API calls executed during this graph run.
        model_name: Groq model ID used for this run.
        strict_verify: When True, runs post-generation hallucination & relevance checks.
        verification_route: Next route decided by verify_generation ('end', 'generate', 'transform_query').
        verification_reason: Concise explanation from the verification judge.
        grading_reason: Concise explanation from the batch document grader.
    """

    question: str
    original_question: str
    generation: str
    web_search_needed: bool
    documents: List[Document]
    candidate_chunks: List[Dict[str, Any]]
    retry_count: int
    groq_calls: int
    model_name: str
    strict_verify: bool
    verification_route: str
    verification_reason: str
    grading_reason: str
