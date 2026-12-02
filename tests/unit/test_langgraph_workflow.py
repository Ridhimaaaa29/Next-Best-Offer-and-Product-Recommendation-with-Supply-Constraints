"""Unit tests for the LangGraph-orchestrated MCP multi-agent workflow."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.app.mcp.client import MCPToolError, MCPToolTrace
from backend.app.mcp.schemas import (
    BatchInventoryOutput,
    BatchPolicyOutput,
    CustomerContext,
    CustomerProfile,
    DecisionEngineOutput,
    FinalizeOutput,
    FinalRecommendation,
    InventoryDetails,
    PolicyOutput,
    RecommendationOutput,
    ScoredCandidate,
)
from backend.app.mcp.workflow import SharedWorkflowState, WorkflowGraphState, build_nbo_workflow_graph


def _make_customer_context(customer_id: str = "CUST_0001") -> CustomerContext:
    return CustomerContext(
        customer=CustomerProfile(
            customer_id=customer_id,
            customer_segment="Premium",
            age_group="26-35",
            location="NY",
            membership_tier="Gold",
            reward_points=500,
            preferred_category="Electronics",
            customer_status="active",
            total_orders=5,
            total_spend=450.0,
            last_purchase_date="2026-05-01",
            average_order_value=90.0,
        ),
        interactions=[],
    )


def _make_recommendations(customer_id: str = "CUST_0001") -> RecommendationOutput:
    return RecommendationOutput(
        customer_id=customer_id,
        candidate_count=2,
        candidates=[
            ScoredCandidate(
                product_id="PROD_A",
                product_name="Alpha Speaker",
                category="Electronics",
                subcategory="Audio",
                brand="BrandA",
                unit_price=99.0,
                product_rating=4.6,
                product_popularity=0.85,
                product_status="active",
                recommendation_score=0.92,
                score_breakdown={"composite_score": 0.92},
            ),
            ScoredCandidate(
                product_id="PROD_B",
                product_name="Beta Headphones",
                category="Electronics",
                subcategory="Audio",
                brand="BrandB",
                unit_price=129.0,
                product_rating=4.4,
                product_popularity=0.75,
                product_status="active",
                recommendation_score=0.81,
                score_breakdown={"composite_score": 0.81},
            ),
        ],
    )


def _make_inventory(product_id: str, status: str = "verified", stock: float = 25.0) -> InventoryDetails:
    return InventoryDetails(
        product_id=product_id,
        product_status="active",
        available_stock=stock,
        inventory_status="available",
        gross_margin_pct=0.38,
        shipping_days=2,
        reward_eligible=True,
        promotion_eligible=True,
        reorder_point=5,
        max_discount_pct=0.20,
        data_freshness_status="verified_fresh",
        verification_status=status,
    )


def _initial_graph_state(customer_id: str = "CUST_0001") -> WorkflowGraphState:
    return {
        "workflow_state": SharedWorkflowState(
            customer_id=customer_id,
            top_k=5,
            reward_context=False,
            promotion_context=False,
            express_context=False,
        ),
        "feasible_inputs": [],
        "finalize_candidates": [],
        "route": "continue",
        "laya_error": None,
    }


def _mock_client(tool_handlers: dict[str, object]) -> MagicMock:
    client = MagicMock()
    client.server_tools = [
        "get_customer_context",
        "generate_recommendations",
        "get_inventory_details",
        "get_inventory_details_batch",
        "evaluate_policy",
        "evaluate_policy_batch",
        "run_laya_decision",
        "finalize_decision",
    ]
    client.traces = []

    async def _call_tool(name, req, resp_cls):
        client.traces.append(
            MCPToolTrace(tool=name, arguments={}, status="success", duration_ms=1.0)
        )
        handler = tool_handlers[name]
        if isinstance(handler, Exception):
            raise handler
        if callable(handler):
            return handler(req)
        return handler

    client.call_tool = AsyncMock(side_effect=_call_tool)
    return client


@pytest.mark.asyncio
async def test_langgraph_end_to_end_laya_success_order_and_state():
    client = _mock_client(
        {
            "get_customer_context": _make_customer_context(),
            "generate_recommendations": _make_recommendations(),
            "get_inventory_details_batch": BatchInventoryOutput(
                items={
                    "PROD_A": _make_inventory("PROD_A"),
                    "PROD_B": _make_inventory("PROD_B"),
                }
            ),
            "evaluate_policy_batch": BatchPolicyOutput(
                results={
                    "PROD_A": PolicyOutput(product_id="PROD_A", decision="PASS", reasons=[], flags=[]),
                    "PROD_B": PolicyOutput(product_id="PROD_B", decision="EXCLUDE", reasons=["Low margin"], flags=[]),
                }
            ),
            "run_laya_decision": DecisionEngineOutput(
                status="LAYA",
                selected_product_id="PROD_A",
                explanation="Laya selected PROD_A.",
                weights={"relevance": 0.45, "margin": 0.25, "diversity": 0.15, "friction": 0.15},
                objective_scores={"PROD_A": {"weighted_score": 0.88}},
                ranked_candidates=[
                    {
                        "product_id": "PROD_A",
                        "product_name": "Alpha Speaker",
                        "recommendation_score": 0.92,
                        "weighted_score": 0.88,
                        "rank": 1,
                    }
                ],
            ),
            "finalize_decision": FinalizeOutput(
                status="SUCCESS",
                recommendations=[
                    FinalRecommendation(
                        product_id="PROD_A",
                        product_name="Alpha Speaker",
                        recommendation_score=0.92,
                        policy_decision="PASS",
                        weighted_score=0.88,
                        rank=1,
                    )
                ],
                excluded_candidates=[],
            ),
        }
    )

    graph = build_nbo_workflow_graph(client)
    gstate = _initial_graph_state()
    await graph.ainvoke(gstate)
    wf = gstate["workflow_state"]

    assert [a.agent for a in wf.agents] == [
        "Customer Agent",
        "Recommendation Agent",
        "Inventory Agent",
        "Policy Agent",
        "Decision Agent",
        "Final Decision Agent",
    ]
    assert wf.selected_product_id == "PROD_A"
    assert wf.laya_status == "SUCCESS"
    assert wf.decision_method == "LAYA"
    assert wf.fallback_used is False
    assert wf.final_validation["decision"] == "PASS"
    assert len(wf.final.recommendations) == 1
    assert len(wf.final.excluded_candidates) == 1


@pytest.mark.asyncio
async def test_langgraph_stops_on_customer_context_failure():
    client = _mock_client(
        {"get_customer_context": MCPToolError("Customer not found: CUST_404")}
    )
    graph = build_nbo_workflow_graph(client)
    gstate = _initial_graph_state("CUST_404")
    await graph.ainvoke(gstate)
    wf = gstate["workflow_state"]

    assert len(wf.agents) == 1
    assert wf.agents[0].status == "failed_safe"
    assert "CUST_404" in (wf.error or "")


@pytest.mark.asyncio
async def test_langgraph_stops_on_candidate_generation_failure():
    client = _mock_client(
        {
            "get_customer_context": _make_customer_context(),
            "generate_recommendations": MCPToolError("Model artifact missing"),
        }
    )
    graph = build_nbo_workflow_graph(client)
    gstate = _initial_graph_state()
    await graph.ainvoke(gstate)
    wf = gstate["workflow_state"]

    assert [a.agent for a in wf.agents] == ["Customer Agent", "Recommendation Agent"]
    assert wf.agents[1].status == "failed_safe"


@pytest.mark.asyncio
async def test_langgraph_routes_to_no_feasible_when_all_excluded():
    client = _mock_client(
        {
            "get_customer_context": _make_customer_context(),
            "generate_recommendations": _make_recommendations(),
            "get_inventory_details_batch": BatchInventoryOutput(
                items={
                    "PROD_A": _make_inventory("PROD_A"),
                    "PROD_B": _make_inventory("PROD_B"),
                }
            ),
            "evaluate_policy_batch": BatchPolicyOutput(
                results={
                    "PROD_A": PolicyOutput(product_id="PROD_A", decision="EXCLUDE", reasons=["Out of stock"], flags=[]),
                    "PROD_B": PolicyOutput(product_id="PROD_B", decision="EXCLUDE", reasons=["Stale data"], flags=[]),
                }
            ),
        }
    )
    graph = build_nbo_workflow_graph(client)
    gstate = _initial_graph_state()
    await graph.ainvoke(gstate)
    wf = gstate["workflow_state"]

    assert wf.decision_engine_status == "SKIPPED_NO_FEASIBLE"
    assert wf.final.status == "ALL_CANDIDATES_EXCLUDED"
    assert len(wf.final.excluded_candidates) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "laya_handler",
    [
        MCPToolError("Laya runtime error"),
        DecisionEngineOutput(
            status="LAYA",
            selected_product_id="PROD_UNFEASIBLE",
            explanation="Hallucinated product outside pool",
            ranked_candidates=[],
        ),
    ],
)
async def test_langgraph_routes_to_weighted_fallback_on_laya_error_or_invalid_choice(laya_handler):
    client = _mock_client(
        {
            "get_customer_context": _make_customer_context(),
            "generate_recommendations": _make_recommendations(),
            "get_inventory_details_batch": BatchInventoryOutput(
                items={
                    "PROD_A": _make_inventory("PROD_A"),
                    "PROD_B": _make_inventory("PROD_B"),
                }
            ),
            "evaluate_policy_batch": BatchPolicyOutput(
                results={
                    "PROD_A": PolicyOutput(product_id="PROD_A", decision="PASS", reasons=[], flags=[]),
                    "PROD_B": PolicyOutput(product_id="PROD_B", decision="PASS", reasons=[], flags=[]),
                }
            ),
            "run_laya_decision": laya_handler,
            "finalize_decision": FinalizeOutput(
                status="SUCCESS",
                recommendations=[
                    FinalRecommendation(
                        product_id="PROD_A",
                        product_name="Alpha Speaker",
                        recommendation_score=0.92,
                        policy_decision="PASS",
                        weighted_score=0.80,
                        rank=1,
                    )
                ],
                excluded_candidates=[],
            ),
        }
    )
    graph = build_nbo_workflow_graph(client)
    gstate = _initial_graph_state()
    await graph.ainvoke(gstate)
    wf = gstate["workflow_state"]

    assert wf.fallback_used is True
    assert wf.laya_status == "FALLBACK"
    assert wf.decision_method == "WEIGHTED_DECISION_FALLBACK"
    assert wf.selected_product_id == "PROD_A"
    assert wf.final_validation["decision"] == "PASS"


@pytest.mark.asyncio
async def test_langgraph_inventory_failure_and_final_validation_failure():
    client = _mock_client(
        {
            "get_customer_context": _make_customer_context(),
            "generate_recommendations": _make_recommendations(),
            "get_inventory_details_batch": MCPToolError("Inventory DB timeout"),
            "evaluate_policy_batch": BatchPolicyOutput(
                results={
                    "PROD_A": PolicyOutput(product_id="PROD_A", decision="PASS", reasons=[], flags=[]),
                    "PROD_B": PolicyOutput(product_id="PROD_B", decision="PASS", reasons=[], flags=[]),
                }
            ),
            "run_laya_decision": MCPToolError("Unavailable"),
            "finalize_decision": MCPToolError("Finalize tool failed"),
        }
    )
    graph = build_nbo_workflow_graph(client)
    gstate = _initial_graph_state()
    await graph.ainvoke(gstate)
    wf = gstate["workflow_state"]

    inv_agent = next(a for a in wf.agents if a.agent == "Inventory Agent")
    fin_agent = next(a for a in wf.agents if a.agent == "Final Decision Agent")
    assert inv_agent.status == "completed_with_errors"
    assert fin_agent.status == "failed_safe"
    assert "Finalize tool failed" in (wf.error or "")

