"""Deterministic unit and integration tests for tools, cutoff rules, and verifier against sample_output.csv."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import SAMPLE_OUTPUT_CSV, SAMPLE_REQUESTS_CSV
from main import OUTPUT_COLUMNS, plan_to_csv_row
from schemas import CampaignPlan
from tools import CampaignToolkit, DataRepository
from usage_tracker import UsageTracker
from verifier import verify_case_plan
from vlm_inspector import MediaInspector


def _make_toolkit() -> CampaignToolkit:
    repo = DataRepository()
    tracker = UsageTracker()
    inspector = MediaInspector(client=None, usage_tracker=tracker)
    return CampaignToolkit(repo=repo, media_inspector=inspector)


def test_all_sample_outputs_pass_verifier() -> None:
    toolkit = _make_toolkit()
    with open(SAMPLE_OUTPUT_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 37

    failures = []
    for r in rows:
        plan = CampaignPlan.model_validate(
            {
                "case_id": r["case_id"],
                "allocations_json": json.loads(r["allocations_json"]),
                "unallocated_budget_usd": float(r["unallocated_budget_usd"]),
                "decision_metrics_json": json.loads(r["decision_metrics_json"]),
                "creative_recommendations_json": json.loads(r["creative_recommendations_json"]),
                "comparisons_json": json.loads(r["comparisons_json"]),
                "evidence_refs_json": json.loads(r["evidence_refs_json"]),
                "rationale": r["rationale"],
            }
        )
        res = verify_case_plan(toolkit, plan)
        if not res.passed:
            failures.append((r["case_id"], res.errors))
    assert not failures, f"Sample verification failures: {failures}"


def test_temporal_cutoff_respected() -> None:
    toolkit = _make_toolkit()
    # In case_01 (as_of=2026-06-05), Seattle text ad_12 secondary report is pending (settles_on=2026-06-08)
    perf = toolkit.query_performance("case_01", "2026-06-05")
    ad12_seattle = [
        p for p in perf["eligible_placements"] if p["ad_variant_id"] == "ad_12" and p["scope_id"] == "scope_29"
    ][0]
    assert ad12_seattle["secondary"]["status"] == "pending"
    assert ad12_seattle["secondary"]["value"] is None
    assert ad12_seattle["secondary"]["meets_limit"] is None


def test_ab_tests_and_video_segments() -> None:
    toolkit = _make_toolkit()
    ab = toolkit.query_ab_tests("case_01", "2026-06-05")
    assert len(ab["comparisons"]) == 1
    assert ab["comparisons"][0]["comparison_id"] == "ab-test_01"

    vids = toolkit.query_video_segments("case_34", "2026-06-15")
    assert len(vids["segments"]) >= 2
    assert any(s["timestamp_range"] == "00:04–00:07.8" for s in vids["segments"])


def test_csv_serialization_contract() -> None:
    toolkit = _make_toolkit()
    with open(SAMPLE_OUTPUT_CSV, encoding="utf-8", newline="") as f:
        first = next(csv.DictReader(f))
    plan = CampaignPlan.model_validate(
        {
            "case_id": first["case_id"],
            "allocations_json": json.loads(first["allocations_json"]),
            "unallocated_budget_usd": float(first["unallocated_budget_usd"]),
            "decision_metrics_json": json.loads(first["decision_metrics_json"]),
            "creative_recommendations_json": json.loads(first["creative_recommendations_json"]),
            "comparisons_json": json.loads(first["comparisons_json"]),
            "evidence_refs_json": json.loads(first["evidence_refs_json"]),
            "rationale": first["rationale"],
        }
    )
    row = plan_to_csv_row(plan)
    assert list(row.keys()) == OUTPUT_COLUMNS
    for col in OUTPUT_COLUMNS:
        if col.endswith("_json"):
            assert "\n" not in row[col]
            assert isinstance(json.loads(row[col]), list)


def test_ad_limit_superseding_and_cutoff() -> None:
    toolkit = _make_toolkit()
    # case_54 (as_of=2026-03-26): signed ad-limit_713 ($150, 2026-03-25) supersedes ad-limit_714 ($156, 2026-03-23)
    lim54 = toolkit.query_case_scopes_and_limits("case_54", "2026-03-26")["active_ad_limits"]
    by_ad = {l["ad_id"]: l for l in lim54}
    assert by_ad["ad_41"]["limit_id"] == "ad-limit_713"
    assert by_ad["ad_41"]["max_spend_usd"] == 150.0

    # case_59 (as_of=2026-07-24): ad-limit_738 (2026-07-25) must be excluded by cutoff
    lim59 = toolkit.query_case_scopes_and_limits("case_59", "2026-07-24")["active_ad_limits"]
    limit_ids_59 = {l["limit_id"] for l in lim59}
    assert "ad-limit_737" in limit_ids_59
    assert "ad-limit_738" not in limit_ids_59


def test_multi_delivery_pooling_and_referenced_extract() -> None:
    toolkit = _make_toolkit()
    perf107 = toolkit.query_performance("case_107")
    pooled = [p for p in perf107["eligible_placements"] if len(p["delivery_ids"]) > 1]
    assert pooled, "Expected multi-delivery pooled placement in case_107"
    p = pooled[0]
    assert round(p["spend_usd"], 2) == 582.48
    assert p["qualifying_outcomes"] == 168
    assert p["secondary"]["numerator"] == 80
    assert p["secondary"]["denominator"] == 936

    perf46 = toolkit.query_performance("case_46")
    inelig_ids = {d["delivery_id"] for d in perf46["ineligible_scope_deliveries"]}
    ref_ids = {d["delivery_id"] for d in perf46["referenced_extra_deliveries"]}
    assert "delivery_1963" in (inelig_ids | ref_ids)


def test_agent_loop_trace_and_evaluator_with_mock_client(tmp_path: Path) -> None:
    """Test multi-turn tool dispatch, trace writing, usage tracking, and evaluator using a mocked Gemini response."""
    from types import SimpleNamespace
    from agent import CampaignAgent
    from evaluation.main import evaluate_case

    with open(SAMPLE_OUTPUT_CSV, encoding="utf-8", newline="") as f:
        sample_row = next(csv.DictReader(f))
    expected_plan_payload = {
        "case_id": sample_row["case_id"],
        "allocations_json": json.loads(sample_row["allocations_json"]),
        "unallocated_budget_usd": float(sample_row["unallocated_budget_usd"]),
        "decision_metrics_json": json.loads(sample_row["decision_metrics_json"]),
        "creative_recommendations_json": json.loads(sample_row["creative_recommendations_json"]),
        "comparisons_json": json.loads(sample_row["comparisons_json"]),
        "evidence_refs_json": json.loads(sample_row["evidence_refs_json"]),
        "rationale": sample_row["rationale"],
    }

    turn_calls = [
        SimpleNamespace(
            candidates=[SimpleNamespace(content=None)],
            function_calls=[
                SimpleNamespace(name="get_request_and_brief", args={"case_id": "case_01"}),
                SimpleNamespace(name="query_case_scopes_and_limits", args={"case_id": "case_01"}),
                SimpleNamespace(name="query_performance", args={"case_id": "case_01"}),
                SimpleNamespace(name="query_ab_tests", args={"case_id": "case_01"}),
                SimpleNamespace(name="query_video_segments", args={"case_id": "case_01"}),
                SimpleNamespace(name="inspect_creative_and_peer_ads", args={"case_id": "case_01", "inspect_media": False}),
            ],
            text="",
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=40, total_token_count=140),
        ),
        SimpleNamespace(
            candidates=[SimpleNamespace(content=None)],
            function_calls=[],
            text=json.dumps(expected_plan_payload),
            usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=200, total_token_count=700),
        ),
    ]

    class _FakeModels:
        def __init__(self) -> None:
            self.idx = 0

        def generate_content(self, **kwargs):
            resp = turn_calls[self.idx]
            self.idx += 1
            return resp

    fake_client = SimpleNamespace(models=_FakeModels())
    repo = DataRepository()
    tracker = UsageTracker()
    inspector = MediaInspector(client=None, usage_tracker=tracker)
    toolkit = CampaignToolkit(repo=repo, media_inspector=inspector)
    agent = CampaignAgent(client=fake_client, toolkit=toolkit, usage_tracker=tracker, traces_dir=tmp_path)

    plan, trace = agent.run_case("case_01", save_trace=True)
    assert trace["status"] == "passed"
    assert (tmp_path / "case_01.json").exists()
    assert tracker.summarize(1)["total_tokens"] == 840

    eval_res = evaluate_case(toolkit, "case_01", plan, trace)
    assert eval_res["verdict"] == "PASS"
    assert eval_res["evidence_ok"] and eval_res["reasoning_ok"] and eval_res["decision_ok"]


def test_ollama_agent_loop_with_mock(tmp_path: Path) -> None:
    """Test Ollama tool-calling loop, trace export, and $0.00 cost tracking via mocked _ollama_chat."""
    from agent import CampaignAgent
    from evaluation.main import evaluate_case

    with open(SAMPLE_OUTPUT_CSV, encoding="utf-8", newline="") as f:
        sample_row = next(csv.DictReader(f))
    expected_plan_payload = {
        "case_id": sample_row["case_id"],
        "allocations_json": json.loads(sample_row["allocations_json"]),
        "unallocated_budget_usd": float(sample_row["unallocated_budget_usd"]),
        "decision_metrics_json": json.loads(sample_row["decision_metrics_json"]),
        "creative_recommendations_json": json.loads(sample_row["creative_recommendations_json"]),
        "comparisons_json": json.loads(sample_row["comparisons_json"]),
        "evidence_refs_json": json.loads(sample_row["evidence_refs_json"]),
        "rationale": sample_row["rationale"],
    }

    responses = [
        {
            "prompt_eval_count": 120,
            "eval_count": 45,
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_request_and_brief", "arguments": {"case_id": "case_01"}}},
                    {"function": {"name": "query_case_scopes_and_limits", "arguments": {"case_id": "case_01"}}},
                    {"function": {"name": "query_performance", "arguments": {"case_id": "case_01"}}},
                    {"function": {"name": "query_ab_tests", "arguments": {"case_id": "case_01"}}},
                    {"function": {"name": "query_video_segments", "arguments": {"case_id": "case_01"}}},
                    {"function": {"name": "inspect_creative_and_peer_ads", "arguments": {"case_id": "case_01", "inspect_media": False}}},
                ],
            },
        },
        {
            "prompt_eval_count": 600,
            "eval_count": 250,
            "message": {"role": "assistant", "content": json.dumps(expected_plan_payload)},
        },
    ]

    repo = DataRepository()
    tracker = UsageTracker()
    inspector = MediaInspector(client=None, usage_tracker=tracker, provider="ollama")
    toolkit = CampaignToolkit(repo=repo, media_inspector=inspector)
    agent = CampaignAgent(
        client=None,
        toolkit=toolkit,
        usage_tracker=tracker,
        model="qwen2.5:7b",
        provider="ollama",
        traces_dir=tmp_path,
    )
    idx = {"i": 0}

    def _fake_ollama_chat(messages, *, use_tools=True, json_mode=False):
        r = responses[idx["i"]]
        idx["i"] += 1
        return r

    agent._ollama_chat = _fake_ollama_chat  # type: ignore[method-assign]
    plan, trace = agent.run_case("case_01", save_trace=True)
    assert trace["status"] == "passed"
    assert tracker.summarize(1)["total_estimated_cost_usd"] == 0.0
    assert evaluate_case(toolkit, "case_01", plan, trace)["verdict"] == "PASS"

