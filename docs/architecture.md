# Architecture Overview
## Next-Best-Offer and Product Recommendation with Supply Constraints

### 1. High-Level Architecture
The system decouples **customer demand/preference modeling** from **supply/operational constraints** to guarantee zero-defect, actionable recommendations. Agentic workflow execution is orchestrated by **LangGraph** (`StateGraph`), tool communication runs over **MCP**, **Laya** acts as the primary decision engine with deterministic **WeightedDecisionEngine** fallback, and **Langfuse** provides non-critical workflow & LLM observability.

```mermaid
flowchart TD
    API["POST /api/v1/mcp/workflow"] --> LG["LangGraph StateGraph Orchestrator"]
    LG --> S1["1. customer_context (MCP: get_customer_context)"]
    S1 -->|valid| S2["2. candidate_generation (MCP: generate_recommendations)"]
    S1 -->|failed_safe| END_FAIL["END (FAILED_SAFE / 404)"]
    S2 -->|valid| S3["3. inventory_validation (MCP: get_inventory_details_batch)"]
    S2 -->|failed_safe| END_FAIL
    S3 --> S4["4. policy_evaluation (MCP: evaluate_policy_batch)"]
    S4 -->|no feasible| END_EXCL["END (ALL_CANDIDATES_EXCLUDED)"]
    S4 -->|feasible >= 1| S5["5. laya_decision (MCP: run_laya_decision)"]
    S5 -->|Laya valid| S6["6. final_validation (MCP: finalize_decision + safety)"]
    S5 -->|unavailable / error / invalid| FB["weighted_fallback (WeightedDecisionEngine)"]
    FB --> S6
    S6 --> AUDIT["PostgreSQL DecisionAudit + Langfuse Trace Flush"]
```

#### Separation of Responsibilities
* **LangGraph**: Deterministic `StateGraph` orchestration, typed shared state (`WorkflowGraphState`), and conditional routing.
* **MCP**: Standardized structured tool communication (`backend/app/mcp/server.py`, `client.py`).
* **Laya**: Primary neural decision engine over capped policy-feasible candidates.
* **Weighted Fallback**: Deterministic multi-objective backup (`WeightedDecisionEngine`) when Laya is unavailable or invalid.
* **Gradient Boosting**: ML purchase propensity scoring (`HistGradientBoostingClassifier`, cached singleton artifact).
* **Deterministic Policy Engine**: Authoritative supply, freshness, margin, and eligibility rules (`policy_engine.py`).
* **Langfuse**: Non-critical OpenTelemetry-based tracing (`backend/app/observability/langfuse_client.py`) for workflow stages, MCP tools, and the Groq AI Decision Assistant.

#### Langfuse Configuration & Usage
* Enable by setting `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` (default `https://cloud.langfuse.com`) in `.env`.
* Disable anytime by leaving keys blank or setting `LANGFUSE_ENABLED=false`.
* Prompt/response bodies are omitted by default (`LANGFUSE_TRACE_PROMPTS=false`) and sensitive keys/PII are stripped before export. Observability errors never fail recommendations or assistant calls.

### 2. Core Subsystems

#### A. Backend Application (`backend/app/`)
* **`api/routes/`**: FastAPI REST endpoints (`health.py`, `recommendations.py`, `products.py`, `evaluation.py`, `decisions.py`).
* **`api/schemas/`**: Strict Pydantic v2 data models with `extra="forbid"` on requests.
* **`recommendation/`**:
  * `candidate_generator.py`: Generates candidate products from preferred category excluding prior interactions.
  * `recommendation_model.py`: Gradient Boosting ML propensity scoring with fallback to explainable heuristic weighting.
  * `policy_engine.py`: Deterministic evaluator for business and supply rules.
  * `decision_module.py`: High-level orchestrator executing the full decision pipeline.
* **`domain/`**: Granular business rule definitions (`inventory.py`, `margin.py`, `eligibility.py`, `fulfilment.py`).
* **`decision/`**: Decision optimization primitives (`objectives.py`, `constraints.py`, `baseline_ranker.py`, `validator.py`).
* **`middleware/` & `guardrails/`**: Request ID tracking, timing, structured error handling, and strict output invariant checks.
* **`db/`**: Neon PostgreSQL connection management via SQLAlchemy and raw psycopg.

#### B. Data Pipeline (`data/`)
* **Synthetic Ecosystem**: Generated via `scripts/generate_synthetic_ecosystem.py` and stored in Neon PostgreSQL (7 normalized tables).
* **Processed & Raw**: Historical retail datasets for EDA and baseline benchmarking.

#### C. Machine Learning Engine
* Model: **Gradient Boosting Classifier** (`HistGradientBoostingClassifier`).
* Cross-Validation PR-AUC: **0.7467** (5-Fold Stratified CV).
* Holdout Test ROC-AUC: **0.7470**, PR-AUC: **0.7460**.
* Strict chronological cutoff at `2026-06-01` ensures zero future leakage.
