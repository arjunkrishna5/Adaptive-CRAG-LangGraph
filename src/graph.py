"""
graph.py
--------
Assembles and compiles the complete Adaptive Corrective RAG (CRAG) state machine.
Integrates all action nodes, fixed transitions, and self-reflective conditional edges
into an executable LangGraph application.
"""

from typing import Any, Dict, List, Optional
from langgraph.graph import END, StateGraph

from src.edges import decide_to_generate, grade_generation
from src.nodes import (
    generate,
    grade_documents,
    retrieve,
    transform_query,
    verify_generation,
    web_search,
)
from src.state import GraphState


def create_crag_graph():
    """Constructs and compiles the Adaptive CRAG StateGraph."""
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("generate", generate)
    workflow.add_node("verify_generation", verify_generation)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
        },
    )

    workflow.add_edge("transform_query", "web_search")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", "verify_generation")

    workflow.add_conditional_edges(
        "verify_generation",
        grade_generation,
        {
            "generate": "generate",
            "transform_query": "transform_query",
            "end": END,
        },
    )

    return workflow.compile()


crag_app = create_crag_graph()


def run_crag(
    question: str,
    candidate_chunks: Optional[List[Dict[str, Any]]] = None,
    model_name: Optional[str] = None,
    strict_verify: bool = True,
) -> dict:
    """Executes a question end-to-end through the compiled Adaptive CRAG graph."""
    initial_state: GraphState = {
        "question": question,
        "original_question": question,
        "generation": "",
        "web_search_needed": False,
        "documents": [],
        "candidate_chunks": candidate_chunks or [],
        "retry_count": 0,
        "groq_calls": 0,
        "model_name": model_name or "",
        "strict_verify": strict_verify,
        "verification_route": "end",
        "verification_reason": "",
        "grading_reason": "",
    }
    return crag_app.invoke(initial_state)


if __name__ == "__main__":
    print(f"[OK] Compiled graph: {type(crag_app)}")
    print(crag_app.get_graph().draw_mermaid())
