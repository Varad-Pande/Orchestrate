# Are the Campaigns Working? — Gemini Tool-Using Agent Solution

## Overview
This solution implements a modular, tool-using Gemini LLM/VLM campaign planning agent and deterministic evaluator inside `code/`.

### Architecture
- `code/config.py`: Loads environment configuration (`GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_VLM_MODEL`, `MAX_WORKERS`) and dataset/output paths.
- `code/tools.py`: Read-only SQLite, campaign brief, and creative retrieval toolkit (`get_request_and_brief`, `query_case_scopes_and_limits`, `query_performance`, `query_ab_tests`, `query_video_segments`, `inspect_creative_and_peer_ads`) enforcing `as_of` cutoffs and multi-delivery pooling.
- `code/vlm_inspector.py`: Multimodal Gemini VLM inspector for `.jpg` images and `.mp4` videos in `dataset/media/`, with per-run caching and token tracking.
- `code/agent.py`: Multi-turn Gemini function-calling agent (`CampaignAgent`) with structured Pydantic output (`code/schemas.py`), deterministic verification (`code/verifier.py`), self-repair loop, and per-case JSON trace export (`code/traces/<case_id>.json`).
- `code/usage_tracker.py`: Thread-safe token and cost accounting generating `code/evaluation/usage_report.md`.
- `code/evaluation/main.py`: Full evaluation suite validating evidence retrieval, claim grounding, temporal cutoff, budget/cap/guardrail compliance, and sample accuracy, producing `code/evaluation/evaluation.md`.
- `code/main.py`: CLI entry point producing `output.csv` at the repository root.

### How Comparisons Are Used
- Completed comparisons (`ab_tests.sqlite` with `reported_on <= as_of`) are retrieved via `query_ab_tests`, pooling multi-delivery arms and separating isolated creative changes from confounded multi-element changes.
- When evidence is pending, confounded, or additional evidence is requested, the agent proposes controlled `status: "proposed"` A/B tests with explicit `arms`, `varied`, `held_fixed`, `decision_rule`, and budget/deadline feasibility fields (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline`) without deducting proposed test costs from rollout `allocations_json`.

### How the Evaluator Reviews Decisions
- **Evidence:** Checks the agent trace (`code/traces/<case_id>.json`) to verify retrieval of briefs, scopes, limits, performance, and conditional A/B test / video segment / creative inspections, plus non-empty citations.
- **Reasoning:** Verifies `decision_metrics_json` accuracy against SQLite ground truth as of `as_of`, checks temporal cutoff compliance, and verifies test feasibility/comparison analysis.
- **Decision:** Verifies budget reconciliation (`sum(allocations) + unallocated == budget_usd`), scope eligibility, scope and ad spend caps, and secondary metric guardrail satisfaction (`meets_limit == True`).

## Setup & Reproduction
1. Install dependencies (Python 3.12+):
   ```bash
   pip install -r code/requirements.txt
   ```
2. Configure `GEMINI_API_KEY` (e.g., copy `code/.env.example` to `.env` at the repository root and fill in your key).
3. Run offline deterministic tests:
   ```bash
   pytest code/tests
   ```
4. Validate on the 37 sample requests:
   ```bash
   python code/main.py --sample
   python code/evaluation/main.py --sample
   ```
5. Generate the full 500-case submission `output.csv`, scored traces, and evaluation/usage reports:
   ```bash
   python code/main.py
   python code/evaluation/main.py
   ```

## Model Costs & Nondeterminism
- Uses `temperature=0.1` for deterministic-leaning reasoning and structured JSON output; minor wording variations in `rationale`, `detail`, and proposed test phrasing may occur across runs.
- Token counts and estimated USD costs for the exact submission run are logged per call in `code/evaluation/usage_report.md`.

