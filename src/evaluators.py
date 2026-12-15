"""
evaluators.py
-------------
Implements structured LLM judges for the Adaptive Corrective RAG (CRAG) workflow:
1. Batch Document Relevance Grader: Scores all retrieved chunks in a single LLM call.
2. Combined Post-Generation Verifier: Checks both factual grounding (anti-hallucination)
   and direct answer relevance in a single LLM call.

Also preserves single-item Pydantic schemas and adds a robust JSON-parsing fallback
so structured evaluation works across all Groq models.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Type, TypeVar

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
SUPPORTED_GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

SchemaT = TypeVar("SchemaT", bound=BaseModel)


# ============================================================================
# 1. Pydantic Schemas for Structured Output
# ============================================================================

class BatchGradeDocuments(BaseModel):
    """Structured relevance judgment across multiple candidate chunks."""

    relevant_indices: List[int] = Field(
        default_factory=list,
        description="1-based indices of chunks that are relevant to answering the question.",
    )
    reasoning: str = Field(
        default="",
        description="One concise sentence summarizing why chunks were kept or rejected.",
    )


class GradeGenerationCombined(BaseModel):
    """Combined hallucination and answer-relevance check in one call."""

    is_grounded: Literal["yes", "no"] = Field(
        description="'yes' if every claim in the answer is supported by the context, else 'no'."
    )
    answers_question: Literal["yes", "no"] = Field(
        description="'yes' if the answer directly addresses the user's question, else 'no'."
    )
    brief_reason: str = Field(
        default="",
        description="One concise sentence explaining the verification outcome.",
    )


class GradeDocuments(BaseModel):
    """Binary relevance score for a single retrieved document."""

    binary_score: Literal["yes", "no"] = Field(
        description="Document is relevant to the question, 'yes' or 'no'."
    )


class GradeHallucinations(BaseModel):
    """Binary score for factual grounding check."""

    binary_score: Literal["yes", "no"] = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'."
    )


class GradeAnswer(BaseModel):
    """Binary score for answer relevance check."""

    binary_score: Literal["yes", "no"] = Field(
        description="Answer addresses the user's question, 'yes' or 'no'."
    )


# ============================================================================
# 2. LLM Initialization & Universal Structured Invocation
# ============================================================================

def get_judge_llm(temperature: float = 0, model_name: Optional[str] = None):
    """
    Initializes and returns the configured Groq LLM (with optional OpenAI fallback).
    """
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    chosen_model = (model_name or DEFAULT_GROQ_MODEL).strip()

    if groq_api_key and not groq_api_key.startswith("gsk_your_"):
        return ChatGroq(
            model_name=chosen_model,
            temperature=temperature,
            api_key=groq_api_key,
            request_timeout=25,
        )

    if openai_api_key and not openai_api_key.startswith("sk-your_"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model_name="gpt-4o-mini",
            temperature=temperature,
            api_key=openai_api_key,
            request_timeout=25,
        )

    return ChatGroq(
        model_name=chosen_model,
        temperature=temperature,
        request_timeout=25,
    )


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extracts the first JSON object from model output text."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    candidate = fenced.group(1) if fenced else raw_text
    brace_match = re.search(r"\{.*\}", candidate, re.DOTALL)
    if not brace_match:
        raise ValueError(f"No JSON object found in response: {raw_text[:200]}")
    return json.loads(brace_match.group(0))


def invoke_structured(
    prompt: ChatPromptTemplate,
    schema_cls: Type[SchemaT],
    inputs: Dict[str, Any],
    model_name: Optional[str] = None,
) -> SchemaT:
    """
    Invokes a structured output chain with automatic JSON-mode text fallback
    for models that reject forced tool-calling.
    """
    llm = get_judge_llm(temperature=0, model_name=model_name)
    try:
        chain = prompt | llm.with_structured_output(schema_cls)
        return chain.invoke(inputs)
    except Exception:
        json_hint = (
            "\n\nRespond ONLY with a valid JSON object matching this schema fields: "
            f"{list(schema_cls.model_fields.keys())}."
        )
        fallback_prompt = ChatPromptTemplate.from_messages(
            prompt.messages + [("system", json_hint)]
        )
        raw_text = (fallback_prompt | llm | StrOutputParser()).invoke(inputs)
        parsed = _extract_json_object(raw_text)
        return schema_cls.model_validate(parsed)


# ============================================================================
# 3. Judge Helpers
# ============================================================================

def grade_documents_batch(
    question: str,
    documents: List[Any],
    model_name: Optional[str] = None,
) -> BatchGradeDocuments:
    """Grades all retrieved candidate chunks in a single LLM call."""
    formatted_chunks = "\n\n".join(
        f"[{idx}] (Source: {doc.metadata.get('source', 'doc')})\n{doc.page_content}"
        for idx, doc in enumerate(documents, 1)
    )

    system_prompt = (
        "You are an expert retrieval evaluator.\n"
        "Given a user question and numbered document chunks, return the 1-based indices "
        "of ONLY the chunks that contain factual information directly useful for answering the question.\n"
        "If none of the chunks meaningfully help answer the question, return relevant_indices as an empty list []."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "Question: {question}\n\nCandidate Chunks:\n{chunks}"),
        ]
    )
    return invoke_structured(
        prompt=prompt,
        schema_cls=BatchGradeDocuments,
        inputs={"question": question, "chunks": formatted_chunks},
        model_name=model_name,
    )


def verify_generation_combined(
    question: str,
    documents_text: str,
    generation: str,
    model_name: Optional[str] = None,
) -> GradeGenerationCombined:
    """Verifies both factual grounding and question relevance in one LLM call."""
    system_prompt = (
        "You are an expert RAG verification judge.\n"
        "Evaluate two criteria for the assistant's answer:\n"
        "1. is_grounded: 'yes' ONLY if all factual claims are supported by the retrieved facts; otherwise 'no'.\n"
        "2. answers_question: 'yes' ONLY if the answer directly resolves the user's question; otherwise 'no'."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "User Question: {question}\n\nRetrieved Facts:\n{documents}\n\nGenerated Answer:\n{generation}",
            ),
        ]
    )
    return invoke_structured(
        prompt=prompt,
        schema_cls=GradeGenerationCombined,
        inputs={
            "question": question,
            "documents": documents_text,
            "generation": generation,
        },
        model_name=model_name,
    )


# Legacy chain builders kept for eval.py compatibility
def get_retrieval_grader(llm=None):
    llm = llm or get_judge_llm(temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Assess whether the retrieved document is relevant to the user question. Return 'yes' or 'no'.",
            ),
            ("human", "Retrieved document:\n\n{document}\n\nUser question: {question}"),
        ]
    )
    return prompt | llm.with_structured_output(GradeDocuments)


def get_hallucination_grader(llm=None):
    llm = llm or get_judge_llm(temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Assess whether the LLM generation is grounded in the retrieved facts. Return 'yes' or 'no'.",
            ),
            ("human", "Set of facts:\n\n{documents}\n\nLLM generation:\n\n{generation}"),
        ]
    )
    return prompt | llm.with_structured_output(GradeHallucinations)


def get_answer_grader(llm=None):
    llm = llm or get_judge_llm(temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Assess whether the LLM answer directly resolves the user's question. Return 'yes' or 'no'.",
            ),
            ("human", "User question:\n\n{question}\n\nLLM generation:\n\n{generation}"),
        ]
    )
    return prompt | llm.with_structured_output(GradeAnswer)
