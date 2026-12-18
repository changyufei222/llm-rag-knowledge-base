from __future__ import annotations

from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from ragkb.config import Settings
from ragkb.service import (
    evaluate_query_quality,
    generate_query_answer,
    plan_query_execution,
    retrieve_query_contexts,
)


class RAGState(TypedDict, total=False):
    query: str
    route: str
    route_info: Dict[str, Any]
    contexts: List[Dict[str, Any]]
    answer: str
    filters: List
    forced_route: str
    reasoning_steps: List[Dict[str, Any]]
    evidence_bundle: Dict[str, Any]
    quality_checks: Dict[str, Any]
    compression_stats: Dict[str, Any]
    diagnostics: Dict[str, Any]


def build_graph(settings: Settings, top_k: int = 5):
    graph = StateGraph(RAGState)

    def route_node(state: RAGState) -> Dict[str, Any]:
        diagnostics = state.get("diagnostics") or {}
        result = plan_query_execution(
            state["query"],
            settings=settings,
            record_type=state.get("forced_route"),
            parsed_filters=state.get("filters", []),
            include_reasoning_steps=True,
            diagnostics=diagnostics,
        )
        return {
            "route": result["route"],
            "route_info": result["route_info"],
            "reasoning_steps": result["reasoning_steps"],
            "diagnostics": diagnostics,
        }

    def retrieve_node(state: RAGState) -> Dict[str, Any]:
        diagnostics = state.get("diagnostics") or {}
        result = retrieve_query_contexts(
            state["query"],
            top_k=top_k,
            settings=settings,
            record_type=state.get("forced_route"),
            parsed_filters=state.get("filters", []),
            route_info=state.get("route_info") or {},
            include_reasoning_steps=True,
            diagnostics=diagnostics,
            reasoning_steps=state.get("reasoning_steps", []),
        )
        return {
            "contexts": result["contexts"],
            "evidence_bundle": result["evidence_bundle"],
            "reasoning_steps": result["reasoning_steps"],
            "diagnostics": diagnostics,
        }

    def answer_node(state: RAGState) -> Dict[str, Any]:
        diagnostics = state.get("diagnostics") or {}
        result = generate_query_answer(
            state["query"],
            contexts=state.get("contexts", []),
            settings=settings,
            evidence_bundle=state.get("evidence_bundle"),
            include_reasoning_steps=True,
            enable_prompt_compression=False,
            diagnostics=diagnostics,
            reasoning_steps=state.get("reasoning_steps", []),
        )
        return {
            "answer": result["answer"],
            "compression_stats": result["compression_stats"],
            "reasoning_steps": result["reasoning_steps"],
            "diagnostics": diagnostics,
        }

    def quality_node(state: RAGState) -> Dict[str, Any]:
        diagnostics = state.get("diagnostics") or {}
        result = evaluate_query_quality(
            state["query"],
            contexts=state.get("contexts", []),
            answer=state.get("answer"),
            evidence_bundle=state.get("evidence_bundle"),
            reasoning_steps=state.get("reasoning_steps", []),
            compression_stats=state.get("compression_stats"),
            include_reasoning_steps=True,
            diagnostics=diagnostics,
        )
        return {
            "quality_checks": result["quality_checks"],
            "reasoning_steps": result["reasoning_steps"],
            "diagnostics": diagnostics,
        }

    graph.add_node("route", route_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("quality", quality_node)

    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "quality")
    graph.add_edge("quality", END)

    graph.set_entry_point("route")
    return graph.compile()


def run_graph(
    query: str,
    settings: Settings,
    top_k: int = 5,
    filters: List | None = None,
    forced_route: str | None = None,
) -> str:
    app = build_graph(settings, top_k=top_k)
    out = app.invoke({"query": query, "filters": filters or [], "forced_route": forced_route, "diagnostics": {}})
    return out.get("answer", "")


def invoke_graph(
    query: str,
    settings: Settings,
    top_k: int = 5,
    filters: List | None = None,
    forced_route: str | None = None,
) -> RAGState:
    app = build_graph(settings, top_k=top_k)
    return app.invoke({"query": query, "filters": filters or [], "forced_route": forced_route, "diagnostics": {}})
