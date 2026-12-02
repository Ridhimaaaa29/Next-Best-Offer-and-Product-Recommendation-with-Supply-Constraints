"""LangGraph-orchestrated deterministic multi-agent workflow over MCP tools.

Six-Stage Architecture (LangGraph StateGraph + MCP Tools + Langfuse Tracing):
  Stage 1 – customer_context     : get_customer_context
  Stage 2 – candidate_generation : generate_recommendations
  Stage 3 – inventory_validation : get_inventory_details_batch / get_inventory_details
  Stage 4 – policy_evaluation    : evaluate_policy_batch / evaluate_policy
  Stage 5 – laya_decision        : run_laya_decision (primary) -> weighted_fallback (conditional)
  Stage 6 – final_validation     : finalize_decision + authoritative inventory safety

LangGraph orchestrates state transitions and conditional routing, MCP provides
standardized tool communication, Laya is the primary decision engine, and
WeightedDecisionEngine provides deterministic fallback over policy-feasible
candidates only.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from backend.app.decision.baseline_ranker import rank_feasible_candidates
from backend.app.decision.weighted_engine import WeightedDecisionEngine
from backend.app.mcp.client import MCPClient, MCPToolError, MCPToolTrace
from backend.app.mcp.schemas import (
    BatchInventoryInput,
    BatchInventoryOutput,
    BatchPolicyInput,
    BatchPolicyOutput,
    CustomerContext,
    CustomerInput,
    DecisionCandidateInput,
    DecisionEngineInput,
    DecisionEngineOutput,
    FinalExclusion,
    FinalizeCandidate,
    FinalizeInput,
    FinalizeOutput,
    FinalRecommendation,
    InventoryDetails,
    InventoryInput,
    PolicyInput,
    PolicyOutput,
    RecommendationInput,
    RecommendationOutput,
)
from backend.app.observability.langfuse_client import (
    flush_traces,
    observe_span,
    safe_update_span,
    trace_context_attributes,
)
from backend.app.recommendation.policy_engine import FRESH_DATA_STATUSES


logger = logging.getLogger("nbo.mcp.workflow")

# All six core tools must be present before the workflow starts.
_REQUIRED_TOOLS: frozenset[str] = frozenset(
    {
        "get_customer_context",
        "generate_recommendations",
        "get_inventory_details",
        "evaluate_policy",
        "run_laya_decision",
        "finalize_decision",
    }
)


class AgentExecution(BaseModel):
    agent: str
    responsibility: str
    status: str
    duration_ms: float
    output: dict[str, Any] | None = None
    error: str | None = None


class MCPWorkflowResult(BaseModel):
    status: str
    customer_id: str
    agents: list[AgentExecution]
    tool_calls: list[MCPToolTrace]
    recommendations: list[FinalRecommendation]
    excluded_candidates: list[FinalExclusion]
    decision_id: str | None = None
    selected_product_id: str | None = None
    laya_selected_product_id: str | None = None
    laya_status: str | None = None
    decision_method: str | None = None
    decision_engine_status: str | None = None
    decision_weights: dict[str, float] | None = None
    objective_scores: dict[str, dict[str, Any]] = {}
    final_ranking: list[dict[str, Any]] = []
    final_validation: dict[str, Any] | None = None
    decision_explanation: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    error: str | None = None


class SharedWorkflowState:
    def __init__(
        self,
        customer_id: str,
        top_k: int,
        reward_context: bool,
        promotion_context: bool,
        express_context: bool,
    ) -> None:
        self.customer_id = customer_id
        self.top_k = top_k
        self.reward_context = reward_context
        self.promotion_context = promotion_context
        self.express_context = express_context
        self.customer_context: CustomerContext | None = None
        self.recommendations: RecommendationOutput | None = None
        self.inventory: dict[str, InventoryDetails] = {}
        self.policy: dict[str, PolicyOutput] = {}
        self.decision_output: DecisionEngineOutput | None = None
        self.selected_product_id: str | None = None
        self.laya_selected_product_id: str | None = None
        self.laya_status: str | None = None
        self.decision_method: str = "NONE"
        self.decision_engine_status: str | None = None
        self.decision_weights: dict[str, float] | None = None
        self.objective_scores: dict[str, dict[str, Any]] = {}
        self.final_ranking: list[dict[str, Any]] = []
        self.final_validation: dict[str, Any] | None = None
        self.decision_explanation: str | None = None
        self.fallback_used: bool = False
        self.fallback_reason: str | None = None
        self.final: FinalizeOutput | None = None
        self.agents: list[AgentExecution] = []
        self.error: str | None = None


class WorkflowGraphState(TypedDict):
    """Typed LangGraph state shared across all 6 workflow stages."""

    workflow_state: SharedWorkflowState
    feasible_inputs: list[DecisionCandidateInput]
    finalize_candidates: list[FinalizeCandidate]
    route: Literal["continue", "failed_safe", "no_feasible", "laya_ok", "fallback"]
    laya_error: str | None


def _record_agent(
    state: SharedWorkflowState,
    agent: str,
    responsibility: str,
    started: float,
    status: str,
    output: BaseModel | dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    if isinstance(output, BaseModel):
        output_data = output.model_dump(mode="json")
    else:
        output_data = output
    state.agents.append(
        AgentExecution(
            agent=agent,
            responsibility=responsibility,
            status=status,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
            output=output_data,
            error=error,
        )
    )


def _policy_excluded_candidates(state: SharedWorkflowState) -> list[FinalExclusion]:
    if state.recommendations is None:
        return []
    exclusions: list[FinalExclusion] = []
    for candidate in state.recommendations.candidates:
        policy = state.policy.get(candidate.product_id)
        if policy is not None and policy.decision != "PASS":
            exclusions.append(
                FinalExclusion(
                    product_id=candidate.product_id,
                    product_name=candidate.product_name,
                    recommendation_score=candidate.recommendation_score,
                    policy_decision="EXCLUDE",
                    policy_reasons=policy.reasons,
                )
            )
    return exclusions


async def _call_traced_mcp_tool(
    client: MCPClient,
    tool_name: str,
    request_model: BaseModel,
    response_model: type[Any],
) -> Any:
    """Invoke an MCP tool wrapped in a non-critical Langfuse tool observation."""
    with observe_span(
        f"mcp.tool.{tool_name}",
        as_type="tool",
        metadata={"tool_name": tool_name},
    ) as tool_span:
        started = time.perf_counter()
        try:
            result = await client.call_tool(tool_name, request_model, response_model)
            safe_update_span(
                tool_span,
                metadata={
                    "tool_name": tool_name,
                    "status": "success",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            return result
        except Exception as exc:
            safe_update_span(
                tool_span,
                level="ERROR",
                status_message=type(exc).__name__,
                metadata={
                    "tool_name": tool_name,
                    "status": "error",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            raise


def build_nbo_workflow_graph(client: MCPClient) -> Any:
    """Build and compile the LangGraph StateGraph orchestrating the 6 MCP stages."""

    async def customer_context_node(graph_state: WorkflowGraphState) -> dict[str, Any]:
        state = graph_state["workflow_state"]
        started = time.perf_counter()
        with observe_span(
            "stage.1.customer_context",
            as_type="agent",
            metadata={"customer_id": state.customer_id},
        ) as span:
            try:
                state.customer_context = await _call_traced_mcp_tool(
                    client,
                    "get_customer_context",
                    CustomerInput(customer_id=state.customer_id),
                    CustomerContext,
                )
                _record_agent(
                    state,
                    "Customer Agent",
                    "Retrieve customer profile and interaction history.",
                    started,
                    "completed",
                    state.customer_context,
                )
                safe_update_span(
                    span,
                    metadata={
                        "status": "completed",
                        "interaction_count": len(state.customer_context.interactions),
                    },
                )
                return {"route": "continue"}
            except MCPToolError as error:
                state.error = str(error)
                _record_agent(
                    state,
                    "Customer Agent",
                    "Retrieve customer profile and interaction history.",
                    started,
                    "failed_safe",
                    error=state.error,
                )
                safe_update_span(span, level="ERROR", status_message="failed_safe")
                return {"route": "failed_safe"}

    async def candidate_generation_node(graph_state: WorkflowGraphState) -> dict[str, Any]:
        state = graph_state["workflow_state"]
        started = time.perf_counter()
        with observe_span(
            "stage.2.candidate_generation",
            as_type="agent",
            metadata={"customer_id": state.customer_id, "limit": max(state.top_k, 20)},
        ) as span:
            try:
                state.recommendations = await _call_traced_mcp_tool(
                    client,
                    "generate_recommendations",
                    RecommendationInput(
                        customer_id=state.customer_id, limit=max(state.top_k, 20)
                    ),
                    RecommendationOutput,
                )
                _record_agent(
                    state,
                    "Recommendation Agent",
                    "Generate and score candidates using the Gradient Boosting pipeline.",
                    started,
                    "completed",
                    state.recommendations,
                )
                safe_update_span(
                    span,
                    metadata={
                        "status": "completed",
                        "candidate_count": state.recommendations.candidate_count,
                    },
                )
                return {"route": "continue"}
            except MCPToolError as error:
                state.error = str(error)
                _record_agent(
                    state,
                    "Recommendation Agent",
                    "Generate and score candidates using the Gradient Boosting pipeline.",
                    started,
                    "failed_safe",
                    error=state.error,
                )
                safe_update_span(span, level="ERROR", status_message="failed_safe")
                return {"route": "failed_safe"}

    async def inventory_validation_node(graph_state: WorkflowGraphState) -> dict[str, Any]:
        state = graph_state["workflow_state"]
        started = time.perf_counter()
        inventory_errors = 0
        candidates = state.recommendations.candidates if state.recommendations else []
        candidate_ids = [c.product_id for c in candidates]

        with observe_span(
            "stage.3.inventory_validation",
            as_type="agent",
            metadata={"candidate_count": len(candidate_ids)},
        ) as span:
            if "get_inventory_details_batch" in client.server_tools and candidate_ids:
                try:
                    batch_inv = await _call_traced_mcp_tool(
                        client,
                        "get_inventory_details_batch",
                        BatchInventoryInput(product_ids=candidate_ids),
                        BatchInventoryOutput,
                    )
                    for pid in candidate_ids:
                        item = batch_inv.items.get(pid)
                        if item is None:
                            inventory_errors += 1
                            state.inventory[pid] = InventoryDetails(
                                product_id=pid,
                                product_status="unknown",
                                available_stock=None,
                                inventory_status=None,
                                gross_margin_pct=None,
                                shipping_days=None,
                                reward_eligible=None,
                                promotion_eligible=None,
                                reorder_point=None,
                                max_discount_pct=None,
                                data_freshness_status=None,
                                verification_status="failed",
                                error="Missing product in batch inventory response.",
                            )
                        else:
                            if item.verification_status == "failed":
                                inventory_errors += 1
                            state.inventory[pid] = item
                except MCPToolError as error:
                    inventory_errors = len(candidate_ids)
                    for pid in candidate_ids:
                        state.inventory[pid] = InventoryDetails(
                            product_id=pid,
                            product_status="unknown",
                            available_stock=None,
                            inventory_status=None,
                            gross_margin_pct=None,
                            shipping_days=None,
                            reward_eligible=None,
                            promotion_eligible=None,
                            reorder_point=None,
                            max_discount_pct=None,
                            data_freshness_status=None,
                            verification_status="failed",
                            error=str(error),
                        )
            else:
                for candidate in candidates:
                    try:
                        state.inventory[candidate.product_id] = await _call_traced_mcp_tool(
                            client,
                            "get_inventory_details",
                            InventoryInput(product_id=candidate.product_id),
                            InventoryDetails,
                        )
                    except MCPToolError as error:
                        inventory_errors += 1
                        state.inventory[candidate.product_id] = InventoryDetails(
                            product_id=candidate.product_id,
                            product_status="unknown",
                            available_stock=None,
                            inventory_status=None,
                            gross_margin_pct=None,
                            shipping_days=None,
                            reward_eligible=None,
                            promotion_eligible=None,
                            reorder_point=None,
                            max_discount_pct=None,
                            data_freshness_status=None,
                            verification_status="failed",
                            error=str(error),
                        )

            verified_count = sum(
                item.verification_status == "verified" for item in state.inventory.values()
            )
            _record_agent(
                state,
                "Inventory Agent",
                "Verify operational stock, margin, fulfilment, freshness, and eligibility data.",
                started,
                "completed" if inventory_errors == 0 else "completed_with_errors",
                {
                    "verified": verified_count,
                    "failed": inventory_errors,
                    "products": [i.model_dump(mode="json") for i in state.inventory.values()],
                },
            )
            safe_update_span(
                span,
                metadata={"verified": verified_count, "failed": inventory_errors},
            )
            return {"route": "continue"}

    async def policy_evaluation_node(graph_state: WorkflowGraphState) -> dict[str, Any]:
        state = graph_state["workflow_state"]
        started = time.perf_counter()
        policy_errors = 0
        candidates = state.recommendations.candidates if state.recommendations else []
        candidate_ids = [c.product_id for c in candidates]

        with observe_span(
            "stage.4.policy_evaluation",
            as_type="agent",
            metadata={
                "candidate_count": len(candidate_ids),
                "reward_context": state.reward_context,
                "promotion_context": state.promotion_context,
                "express_context": state.express_context,
            },
        ) as span:
            if "evaluate_policy_batch" in client.server_tools and candidate_ids:
                try:
                    batch_policy = await _call_traced_mcp_tool(
                        client,
                        "evaluate_policy_batch",
                        BatchPolicyInput(
                            product_ids=candidate_ids,
                            reward_context=state.reward_context,
                            promotion_context=state.promotion_context,
                            express_context=state.express_context,
                        ),
                        BatchPolicyOutput,
                    )
                    for pid in candidate_ids:
                        res = batch_policy.results.get(pid)
                        if res is None:
                            policy_errors += 1
                            state.policy[pid] = PolicyOutput(
                                product_id=pid,
                                decision="EXCLUDE",
                                reasons=["Policy verification failed: missing batch result."],
                                flags=[],
                            )
                        else:
                            state.policy[pid] = res
                except MCPToolError as error:
                    policy_errors = len(candidate_ids)
                    for pid in candidate_ids:
                        state.policy[pid] = PolicyOutput(
                            product_id=pid,
                            decision="EXCLUDE",
                            reasons=[f"Policy verification failed: {error}"],
                            flags=[],
                        )
            else:
                for candidate in candidates:
                    try:
                        state.policy[candidate.product_id] = await _call_traced_mcp_tool(
                            client,
                            "evaluate_policy",
                            PolicyInput(
                                product_id=candidate.product_id,
                                reward_context=state.reward_context,
                                promotion_context=state.promotion_context,
                                express_context=state.express_context,
                            ),
                            PolicyOutput,
                        )
                    except MCPToolError as error:
                        policy_errors += 1
                        state.policy[candidate.product_id] = PolicyOutput(
                            product_id=candidate.product_id,
                            decision="EXCLUDE",
                            reasons=[f"Policy verification failed: {error}"],
                            flags=[],
                        )

            pass_count = sum(item.decision == "PASS" for item in state.policy.values())
            excluded_count = sum(
                item.decision == "EXCLUDE" for item in state.policy.values()
            )
            _record_agent(
                state,
                "Policy Agent",
                "Apply the authoritative deterministic supply and eligibility policy.",
                started,
                "completed" if policy_errors == 0 else "completed_with_errors",
                {
                    "pass": pass_count,
                    "excluded": excluded_count,
                    "failed": policy_errors,
                    "results": [p.model_dump(mode="json") for p in state.policy.values()],
                },
            )

            feasible_inputs: list[DecisionCandidateInput] = []
            for cand in candidates:
                policy = state.policy.get(cand.product_id)
                if policy is not None and policy.decision == "PASS":
                    inv = state.inventory.get(cand.product_id)
                    feasible_inputs.append(
                        DecisionCandidateInput(
                            product_id=cand.product_id,
                            product_name=cand.product_name,
                            recommendation_score=cand.recommendation_score,
                            category=cand.category,
                            subcategory=cand.subcategory,
                            brand=cand.brand,
                            gross_margin_pct=inv.gross_margin_pct if inv else None,
                            available_stock=inv.available_stock if inv else None,
                            inventory_status=inv.inventory_status if inv else None,
                            shipping_days=inv.shipping_days if inv else None,
                            reorder_point=inv.reorder_point if inv else None,
                        )
                    )

            safe_update_span(
                span,
                metadata={
                    "pass": pass_count,
                    "excluded": excluded_count,
                    "feasible_count": len(feasible_inputs),
                    "failed": policy_errors,
                },
            )
            return {
                "feasible_inputs": feasible_inputs,
                "route": "continue" if feasible_inputs else "no_feasible",
            }

    async def no_feasible_candidates_node(graph_state: WorkflowGraphState) -> dict[str, Any]:
        state = graph_state["workflow_state"]
        started = time.perf_counter()
        state.decision_engine_status = "SKIPPED_NO_FEASIBLE"
        state.decision_method = "NONE"
        state.final = FinalizeOutput(
            status="ALL_CANDIDATES_EXCLUDED",
            recommendations=[],
            excluded_candidates=_policy_excluded_candidates(state),
        )
        _record_agent(
            state,
            "Decision Agent",
            "Compare policy-feasible candidates using configured multi-objective weights.",
            started,
            "skipped_no_feasible",
            error="No policy-feasible candidates remain.",
        )
        return {"route": "no_feasible"}

    async def laya_decision_node(graph_state: WorkflowGraphState) -> dict[str, Any]:
        state = graph_state["workflow_state"]
        feasible_inputs = graph_state["feasible_inputs"]
        feasible_ids = {item.product_id for item in feasible_inputs}
        started = time.perf_counter()

        with observe_span(
            "stage.5.laya_decision",
            as_type="agent",
            metadata={"feasible_count": len(feasible_inputs)},
        ) as span:
            try:
                decision_output = await _call_traced_mcp_tool(
                    client,
                    "run_laya_decision",
                    DecisionEngineInput(
                        candidates=feasible_inputs,
                        express_context=state.express_context,
                    ),
                    DecisionEngineOutput,
                )
                state.decision_output = decision_output
                selected_id = decision_output.selected_product_id

                if selected_id not in feasible_ids:
                    raise MCPToolError(
                        f"Laya selected '{selected_id}' which is not in the policy-feasible candidate set."
                    )

                state.decision_weights = decision_output.weights or None
                state.objective_scores = decision_output.objective_scores
                state.decision_explanation = decision_output.explanation
                state.selected_product_id = selected_id

                finalize_candidates: list[FinalizeCandidate] = []
                for item in decision_output.ranked_candidates:
                    pid = str(item["product_id"])
                    if pid in feasible_ids:
                        finalize_candidates.append(
                            FinalizeCandidate(
                                product_id=pid,
                                product_name=str(item["product_name"]),
                                recommendation_score=float(item["recommendation_score"]),
                                objective_scores=item.get("objective_scores"),
                                weighted_score=item.get("weighted_score"),
                                rank=item.get("rank"),
                            )
                        )

                if not finalize_candidates:
                    chosen_in = next(
                        i for i in feasible_inputs if i.product_id == selected_id
                    )
                    finalize_candidates.append(
                        FinalizeCandidate(
                            product_id=chosen_in.product_id,
                            product_name=chosen_in.product_name,
                            recommendation_score=chosen_in.recommendation_score,
                        )
                    )

                if decision_output.status == "FALLBACK":
                    state.fallback_used = True
                    state.fallback_reason = (
                        decision_output.fallback_reason or decision_output.explanation
                    )
                    state.laya_status = "FALLBACK"
                    state.laya_selected_product_id = None
                    state.decision_method = "WEIGHTED_DECISION_FALLBACK"
                    state.decision_engine_status = "FALLBACK"
                    _record_agent(
                        state,
                        "Decision Agent",
                        "Run Laya inference over capped policy-feasible candidates (with weighted fallback).",
                        started,
                        "completed_with_fallback",
                        decision_output,
                        error=state.fallback_reason,
                    )
                else:
                    state.laya_status = "SUCCESS"
                    state.laya_selected_product_id = selected_id
                    state.decision_method = "LAYA"
                    state.decision_engine_status = "LAYA_PRIMARY"
                    _record_agent(
                        state,
                        "Decision Agent",
                        "Run Laya inference over capped policy-feasible candidates (with weighted fallback).",
                        started,
                        "completed",
                        decision_output,
                    )

                safe_update_span(
                    span,
                    metadata={
                        "laya_status": state.laya_status,
                        "decision_method": state.decision_method,
                        "selected_product_id": state.selected_product_id,
                        "fallback_used": state.fallback_used,
                    },
                )
                return {
                    "finalize_candidates": finalize_candidates,
                    "route": "laya_ok",
                    "laya_error": None,
                }
            except MCPToolError as error:
                safe_update_span(
                    span,
                    level="WARNING",
                    status_message="routing_to_weighted_fallback",
                    metadata={"laya_error": str(error)},
                )
                return {
                    "route": "fallback",
                    "laya_error": str(error),
                }

    async def weighted_fallback_node(graph_state: WorkflowGraphState) -> dict[str, Any]:
        state = graph_state["workflow_state"]
        feasible_inputs = graph_state["feasible_inputs"]
        laya_error = graph_state.get("laya_error") or "Laya decision unavailable."
        started = time.perf_counter()

        with observe_span(
            "stage.5b.weighted_fallback",
            as_type="agent",
            metadata={"feasible_count": len(feasible_inputs), "reason": laya_error},
        ) as span:
            state.fallback_used = True
            state.fallback_reason = laya_error
            state.laya_status = "FALLBACK"
            state.laya_selected_product_id = None
            raw_pool = [item.model_dump() for item in feasible_inputs]
            weighted_fb = WeightedDecisionEngine()
            if weighted_fb.enabled:
                state.decision_method = "WEIGHTED_DECISION_FALLBACK"
                state.decision_engine_status = "FALLBACK"
                fb_res = weighted_fb.choose(
                    raw_pool, express_context=state.express_context
                )
                state.decision_weights = fb_res["weights"]
                state.objective_scores = fb_res["objective_scores"]
                fallback_ranked = fb_res["ranked_candidates"]
            else:
                state.decision_method = "DETERMINISTIC_FALLBACK"
                state.decision_engine_status = "FALLBACK"
                fallback_ranked = rank_feasible_candidates(raw_pool, top_k=len(raw_pool))

            state.selected_product_id = str(fallback_ranked[0]["product_id"])
            state.decision_explanation = (
                f"{state.decision_method} selected {state.selected_product_id} "
                f"after Laya tool error: {state.fallback_reason}"
            )
            finalize_candidates = [
                FinalizeCandidate(
                    product_id=str(item["product_id"]),
                    product_name=str(item["product_name"]),
                    recommendation_score=float(item["recommendation_score"]),
                    objective_scores=item.get("objective_scores"),
                    weighted_score=item.get("weighted_score"),
                    rank=item.get("rank", idx + 1),
                )
                for idx, item in enumerate(fallback_ranked)
            ]
            _record_agent(
                state,
                "Decision Agent",
                "Run Laya inference over capped policy-feasible candidates (with weighted fallback).",
                started,
                "completed_with_fallback",
                {
                    "status": "FALLBACK",
                    "selected_product_id": state.selected_product_id,
                    "fallback_reason": state.fallback_reason,
                },
                error=state.fallback_reason,
            )
            safe_update_span(
                span,
                metadata={
                    "decision_method": state.decision_method,
                    "selected_product_id": state.selected_product_id,
                },
            )
            return {"finalize_candidates": finalize_candidates, "route": "continue"}

    async def final_validation_node(graph_state: WorkflowGraphState) -> dict[str, Any]:
        state = graph_state["workflow_state"]
        finalize_candidates = graph_state["finalize_candidates"]
        started = time.perf_counter()

        with observe_span(
            "stage.6.final_validation",
            as_type="agent",
            metadata={"candidate_count": len(finalize_candidates)},
        ) as span:
            try:
                state.final = await _call_traced_mcp_tool(
                    client,
                    "finalize_decision",
                    FinalizeInput(
                        candidates=finalize_candidates,
                        reward_context=state.reward_context,
                        promotion_context=state.promotion_context,
                        express_context=state.express_context,
                    ),
                    FinalizeOutput,
                )
                state.final = _apply_inventory_safety(state)
                already_excluded = {e.product_id for e in state.final.excluded_candidates}
                merged_exclusions = list(state.final.excluded_candidates)
                for exc in _policy_excluded_candidates(state):
                    if exc.product_id not in already_excluded:
                        merged_exclusions.append(exc)
                state.final = FinalizeOutput(
                    status=state.final.status,
                    recommendations=state.final.recommendations,
                    excluded_candidates=merged_exclusions,
                )

                if state.final.recommendations:
                    winner = state.final.recommendations[0]
                    if winner.product_id != state.selected_product_id:
                        state.fallback_used = True
                        state.fallback_reason = (
                            state.fallback_reason
                            or f"Top candidate '{state.selected_product_id}' failed post-selection revalidation; promoted '{winner.product_id}'."
                        )
                        state.selected_product_id = winner.product_id
                    state.final_validation = {
                        "decision": "PASS",
                        "selected_product_id": winner.product_id,
                        "verified_count": len(state.final.recommendations),
                    }
                    state.final_ranking = [
                        {
                            "rank": rec.rank if rec.rank is not None else idx + 1,
                            "product_id": rec.product_id,
                            "product_name": rec.product_name,
                            "weighted_score": rec.weighted_score,
                            "recommendation_score": rec.recommendation_score,
                            "objective_scores": rec.objective_scores or {},
                        }
                        for idx, rec in enumerate(state.final.recommendations)
                    ]
                    _record_agent(
                        state,
                        "Final Decision Agent",
                        "Revalidate selected candidates against policy and verified inventory.",
                        started,
                        "completed",
                        state.final,
                    )
                else:
                    state.selected_product_id = None
                    state.final_validation = {
                        "decision": "EXCLUDE",
                        "selected_product_id": None,
                        "verified_count": 0,
                    }
                    _record_agent(
                        state,
                        "Final Decision Agent",
                        "Revalidate selected candidates against policy and verified inventory.",
                        started,
                        "completed_none_feasible",
                        state.final,
                        error="No candidate passed final policy revalidation and inventory safety checks.",
                    )
                safe_update_span(
                    span,
                    metadata={
                        "final_status": state.final.status,
                        "final_validation": state.final_validation.get("decision"),
                        "selected_product_id": state.selected_product_id,
                        "excluded_count": len(state.final.excluded_candidates),
                    },
                )
            except MCPToolError as error:
                state.error = str(error)
                _record_agent(
                    state,
                    "Final Decision Agent",
                    "Revalidate selected candidates against policy and verified inventory.",
                    started,
                    "failed_safe",
                    error=state.error,
                )
                safe_update_span(span, level="ERROR", status_message="failed_safe")
            return {"route": "continue"}

    def _route_after_customer(graph_state: WorkflowGraphState) -> str:
        return "failed_safe" if graph_state["route"] == "failed_safe" else "continue"

    def _route_after_candidates(graph_state: WorkflowGraphState) -> str:
        return "failed_safe" if graph_state["route"] == "failed_safe" else "continue"

    def _route_after_policy(graph_state: WorkflowGraphState) -> str:
        return "no_feasible" if graph_state["route"] == "no_feasible" else "continue"

    def _route_after_laya(graph_state: WorkflowGraphState) -> str:
        return "fallback" if graph_state["route"] == "fallback" else "laya_ok"

    graph = StateGraph(WorkflowGraphState)
    graph.add_node("customer_context", customer_context_node)
    graph.add_node("candidate_generation", candidate_generation_node)
    graph.add_node("inventory_validation", inventory_validation_node)
    graph.add_node("policy_evaluation", policy_evaluation_node)
    graph.add_node("no_feasible_candidates", no_feasible_candidates_node)
    graph.add_node("laya_decision", laya_decision_node)
    graph.add_node("weighted_fallback", weighted_fallback_node)
    graph.add_node("final_validation", final_validation_node)

    graph.add_edge(START, "customer_context")
    graph.add_conditional_edges(
        "customer_context",
        _route_after_customer,
        {"continue": "candidate_generation", "failed_safe": END},
    )
    graph.add_conditional_edges(
        "candidate_generation",
        _route_after_candidates,
        {"continue": "inventory_validation", "failed_safe": END},
    )
    graph.add_edge("inventory_validation", "policy_evaluation")
    graph.add_conditional_edges(
        "policy_evaluation",
        _route_after_policy,
        {"continue": "laya_decision", "no_feasible": "no_feasible_candidates"},
    )
    graph.add_edge("no_feasible_candidates", END)
    graph.add_conditional_edges(
        "laya_decision",
        _route_after_laya,
        {"laya_ok": "final_validation", "fallback": "weighted_fallback"},
    )
    graph.add_edge("weighted_fallback", "final_validation")
    graph.add_edge("final_validation", END)

    return graph.compile()


async def _run_workflow(
    customer_id: str,
    top_k: int,
    reward_context: bool,
    promotion_context: bool,
    express_context: bool,
) -> MCPWorkflowResult:
    state = SharedWorkflowState(
        customer_id,
        top_k,
        reward_context,
        promotion_context,
        express_context,
    )
    workflow_started = time.perf_counter()

    with trace_context_attributes(
        trace_name="nbo.langgraph.mcp_workflow",
        user_id=customer_id,
        tags=["langgraph", "mcp", "nbo"],
    ):
        with observe_span(
            "nbo.langgraph.workflow",
            as_type="chain",
            input_data={
                "customer_id": customer_id,
                "top_k": top_k,
                "reward_context": reward_context,
                "promotion_context": promotion_context,
                "express_context": express_context,
            },
            metadata={"workflow_name": "nbo_langgraph_mcp_workflow"},
        ) as root_span:
            try:
                async with MCPClient() as client:
                    if not _REQUIRED_TOOLS.issubset(client.server_tools):
                        missing = _REQUIRED_TOOLS - set(client.server_tools)
                        raise MCPToolError(
                            f"MCP server did not expose the required tools. Missing: {sorted(missing)}"
                        )

                    compiled_graph = build_nbo_workflow_graph(client)
                    initial_graph_state: WorkflowGraphState = {
                        "workflow_state": state,
                        "feasible_inputs": [],
                        "finalize_candidates": [],
                        "route": "continue",
                        "laya_error": None,
                    }
                    final_graph_state = await compiled_graph.ainvoke(initial_graph_state)
                    result = _result(state, client.traces)
                    feasible_count = len(final_graph_state.get("feasible_inputs", []))
                    safe_update_span(
                        root_span,
                        output={
                            "status": result.status,
                            "selected_product_id": result.selected_product_id,
                            "decision_method": result.decision_method,
                            "fallback_used": result.fallback_used,
                        },
                        metadata={
                            "workflow_name": "nbo_langgraph_mcp_workflow",
                            "customer_id": customer_id,
                            "decision_method": result.decision_method,
                            "laya_status": result.laya_status,
                            "fallback_used": result.fallback_used,
                            "candidate_count": (
                                state.recommendations.candidate_count
                                if state.recommendations
                                else 0
                            ),
                            "feasible_candidate_count": feasible_count,
                            "excluded_candidate_count": len(result.excluded_candidates),
                            "final_validation_status": (
                                (result.final_validation or {}).get("decision")
                                if result.final_validation
                                else None
                            ),
                            "duration_ms": round(
                                (time.perf_counter() - workflow_started) * 1000, 2
                            ),
                        },
                    )
                    flush_traces()
                    return result

            except Exception as error:
                logger.exception("MCP workflow failed before completion")
                state.error = str(error)
                safe_update_span(
                    root_span,
                    level="ERROR",
                    status_message=type(error).__name__,
                    metadata={
                        "workflow_name": "nbo_langgraph_mcp_workflow",
                        "error_type": type(error).__name__,
                        "duration_ms": round(
                            (time.perf_counter() - workflow_started) * 1000, 2
                        ),
                    },
                )
                flush_traces()
                return _result(state, [])


def _apply_inventory_safety(state: SharedWorkflowState) -> FinalizeOutput:
    """Prevent failed, unknown, zero-stock, or stale inventory checks from becoming actionable."""
    if state.final is None:
        return FinalizeOutput(
            status="ALL_CANDIDATES_EXCLUDED", recommendations=[], excluded_candidates=[]
        )
    safe_recommendations: list[FinalRecommendation] = []
    additional_exclusions: list[FinalExclusion] = []
    for recommendation in state.final.recommendations:
        inventory = state.inventory.get(recommendation.product_id)
        policy = state.policy.get(recommendation.product_id)
        freshness_ok = (
            inventory is not None
            and inventory.data_freshness_status is not None
            and str(inventory.data_freshness_status).strip().lower() in FRESH_DATA_STATUSES
        )
        if (
            inventory is not None
            and inventory.verification_status == "verified"
            and inventory.available_stock is not None
            and inventory.available_stock > 0
            and str(inventory.inventory_status or "").strip().lower() != "unknown"
            and freshness_ok
            and policy is not None
            and policy.decision == "PASS"
        ):
            safe_recommendations.append(recommendation)
        else:
            if policy is None or policy.decision != "PASS":
                reason = (
                    policy.reasons
                    if policy and policy.reasons
                    else ["Policy was not verified as PASS."]
                )
            elif inventory is not None and not freshness_ok:
                reason = [
                    f"Operational inventory data is stale or unverified ({inventory.data_freshness_status})."
                ]
            else:
                reason = [
                    inventory.error
                    if inventory and inventory.error
                    else "Inventory was not verified as available."
                ]
            additional_exclusions.append(
                FinalExclusion(
                    product_id=recommendation.product_id,
                    product_name=recommendation.product_name,
                    recommendation_score=recommendation.recommendation_score,
                    policy_decision="EXCLUDE",
                    policy_reasons=reason,
                )
            )
    safe_recommendations = safe_recommendations[: state.top_k]
    exclusions = list(state.final.excluded_candidates)
    exclusions.extend(additional_exclusions)
    return FinalizeOutput(
        status="SUCCESS" if safe_recommendations else "ALL_CANDIDATES_EXCLUDED",
        recommendations=safe_recommendations,
        excluded_candidates=exclusions,
    )


def _result(
    state: SharedWorkflowState, traces: list[MCPToolTrace]
) -> MCPWorkflowResult:
    final = state.final or FinalizeOutput(
        status="ALL_CANDIDATES_EXCLUDED",
        recommendations=[],
        excluded_candidates=[],
    )
    status = final.status if state.error is None else "FAILED_SAFE"
    return MCPWorkflowResult(
        status=status,
        customer_id=state.customer_id,
        agents=state.agents,
        tool_calls=traces,
        recommendations=final.recommendations,
        excluded_candidates=final.excluded_candidates,
        selected_product_id=state.selected_product_id,
        laya_selected_product_id=state.laya_selected_product_id,
        laya_status=state.laya_status,
        decision_method=state.decision_method,
        decision_engine_status=state.decision_engine_status,
        decision_weights=state.decision_weights,
        objective_scores=state.objective_scores,
        final_ranking=state.final_ranking,
        final_validation=state.final_validation,
        decision_explanation=state.decision_explanation,
        fallback_used=state.fallback_used,
        fallback_reason=state.fallback_reason,
        error=state.error,
    )


def run_mcp_workflow(
    customer_id: str,
    top_k: int = 5,
    reward_context: bool = False,
    promotion_context: bool = False,
    express_context: bool = False,
) -> MCPWorkflowResult:
    """Run the LangGraph-orchestrated local MCP client-server workflow."""
    return asyncio.run(
        _run_workflow(
            customer_id=customer_id,
            top_k=top_k,
            reward_context=reward_context,
            promotion_context=promotion_context,
            express_context=express_context,
        )
    )
