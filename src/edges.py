"""
edges.py
--------
Defines pure, read-only conditional routing functions (edges) for the Adaptive CRAG graph:
1. decide_to_generate: Routes to 'generate' if local chunks are sufficient,
   or 'transform_query' if live web search fallback is required.
2. grade_generation: Routes after verify_generation based on verification_route
   and the circuit breaker (MAX_RETRIES).
"""

from src.state import GraphState

MAX_RETRIES = 2


def decide_to_generate(state: GraphState) -> str:
    """Routes to web search fallback when local documents are insufficient."""
    if state.get("web_search_needed", False):
        return "transform_query"
    return "generate"


def grade_generation(state: GraphState) -> str:
    """
    Pure routing edge inspected after verify_generation.
    Does not mutate state; retry_count is persisted by the generate node.
    """
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "end"

    route = state.get("verification_route", "end")
    if route in {"generate", "transform_query", "end"}:
        return route
    return "end"


if __name__ == "__main__":
    print("[TEST] decide_to_generate local:", decide_to_generate({"web_search_needed": False}))
    print("[TEST] decide_to_generate web:", decide_to_generate({"web_search_needed": True}))
    print("[TEST] grade_generation breaker:", grade_generation({"retry_count": MAX_RETRIES, "verification_route": "generate"}))
