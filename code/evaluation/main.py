"""End-to-end evaluator for campaign agent outputs and traces."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import (
    DEFAULT_OUTPUT_CSV,
    EVAL_DIR,
    MARKETING_REQUESTS_CSV,
    SAMPLE_OUTPUT_CSV,
    SAMPLE_REQUESTS_CSV,
    TRACES_DIR,
)
from schemas import CampaignPlan
from tools import CampaignToolkit, DataRepository
from usage_tracker import UsageTracker
from verifier import verify_case_plan
from vlm_inspector import MediaInspector


def _parse_csv_row_to_plan(row: dict[str, str]) -> CampaignPlan:
    return CampaignPlan.model_validate(
        {
            "case_id": row["case_id"],
            "allocations_json": json.loads(row["allocations_json"]),
            "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
            "decision_metrics_json": json.loads(row["decision_metrics_json"]),
            "creative_recommendations_json": json.loads(row["creative_recommendations_json"]),
            "comparisons_json": json.loads(row["comparisons_json"]),
            "evidence_refs_json": json.loads(row["evidence_refs_json"]),
            "rationale": row["rationale"],
        }
    )


def evaluate_case(
    toolkit: CampaignToolkit,
    case_id: str,
    plan: CampaignPlan | None,
    trace: dict[str, Any] | None,
    expected_plan: CampaignPlan | None = None,
) -> dict[str, Any]:
    req_brief = toolkit.get_request_and_brief(case_id)
    req = req_brief["request"]
    as_of = req["as_of"]
    q_lower = req["question"].lower()

    issues: list[str] = []
    notes: list[str] = []

    if plan is None:
        return {
            "case_id": case_id,
            "verdict": "FAIL",
            "evidence_ok": False,
            "reasoning_ok": False,
            "decision_ok": False,
            "sample_alloc_match": False if expected_plan else None,
            "issues": ["Missing prediction row in output CSV."],
            "notes": [],
        }

    # 1. Evidence retrieval check from trace
    evidence_ok = True
    called_tools: set[str] = set()
    if trace is None:
        evidence_ok = False
        issues.append("Missing agent trace JSON.")
    else:
        called_tools = {tc["tool"] for tc in trace.get("tool_calls", [])}
        for required_tool in ("get_request_and_brief", "query_case_scopes_and_limits", "query_performance"):
            if required_tool not in called_tools:
                evidence_ok = False
                issues.append(f"Trace missing required tool call: {required_tool}.")

        ab_data = toolkit.query_ab_tests(case_id, as_of)
        if ab_data["comparisons"] and "query_ab_tests" not in called_tools:
            evidence_ok = False
            issues.append("Completed A/B tests exist by cutoff, but query_ab_tests was not called.")

        vid_data = toolkit.query_video_segments(case_id, as_of)
        if vid_data["segments"] and any(k in q_lower for k in ("timestamp", "video", "opening", "playback", "cta")) and "query_video_segments" not in called_tools:
            evidence_ok = False
            issues.append("Video segment query was relevant, but query_video_segments was not called.")

        if any(k in q_lower for k in ("creative", "copy", "image", "video", "peer", "opening", "caption", "artwork")) and "inspect_creative_and_peer_ads" not in called_tools:
            evidence_ok = False
            issues.append("Creative/peer inspection was relevant, but inspect_creative_and_peer_ads was not called.")

    if not plan.evidence_refs_json:
        evidence_ok = False
        issues.append("evidence_refs_json is empty.")

    # 2. Deterministic verifier (Decision + Reasoning/Grounding + Cutoff)
    v_res = verify_case_plan(toolkit, plan)
    decision_ok = (
        v_res.checks.get("budget_reconciliation", False)
        and v_res.checks.get("scope_eligibility", False)
        and v_res.checks.get("spend_caps", False)
        and v_res.checks.get("secondary_guardrail", False)
    )
    reasoning_ok = (
        v_res.checks.get("decision_metrics_grounding", False)
        and v_res.checks.get("temporal_cutoff", False)
        and bool(plan.rationale.strip())
    )
    issues.extend(v_res.errors)

    # Check A/B test coverage & proposed test price/deadline fields when applicable
    ab_data = toolkit.query_ab_tests(case_id, as_of)
    completed_ids = {c["comparison_id"] for c in ab_data["comparisons"]}
    cited_cmp_ids = {c.comparison_id for c in plan.comparisons_json if c.status == "analyzed" and c.comparison_id}
    if completed_ids and not (completed_ids & cited_cmp_ids):
        if any(k in q_lower for k in ("test", "comparison", "arm", "readout", "challenger", "experiment")):
            reasoning_ok = False
            issues.append(f"Completed comparison(s) {sorted(completed_ids)} exist by cutoff but none analyzed in comparisons_json.")

    if any(k in q_lower for k in ("propose", "future test", "follow-up", "experiment", "a/b")):
        if not any(c.status == "proposed" for c in plan.comparisons_json):
            notes.append("Question mentions proposing a test/experiment, check comparisons_json.")

    scopes_info = toolkit.query_case_scopes_and_limits(case_id, as_of)
    limit_reasons = " ".join(str(l.get("reason", "")) for l in scopes_info.get("active_ad_limits", [])).lower()
    combined_req_text = f"{q_lower} {limit_reasons}"

    if re.search(r"\$\d+.*per\s+(?:arm|proposed)", combined_req_text) or "media floor" in combined_req_text:
        proposed = [c for c in plan.comparisons_json if c.status == "proposed"]
        if proposed and all(c.fits_budget is None for c in proposed):
            reasoning_ok = False
            issues.append("Request includes test pricing, but proposed comparison lacks fits_budget / estimated_cost_usd.")

    # 3. Sample exact-match check (if ground-truth sample_output provided)
    sample_alloc_match: bool | None = None
    if expected_plan is not None:
        pred_allocs = sorted(
            (a.ad_variant_id, a.scope.scope_id, round(float(a.allocation_usd), 2))
            for a in plan.allocations_json
        )
        exp_allocs = sorted(
            (a.ad_variant_id, a.scope.scope_id, round(float(a.allocation_usd), 2))
            for a in expected_plan.allocations_json
        )
        sample_alloc_match = (pred_allocs == exp_allocs) and (
            abs(float(plan.unallocated_budget_usd) - float(expected_plan.unallocated_budget_usd)) < 0.02
        )
        if not sample_alloc_match:
            notes.append(f"Differs from sample_output: pred={pred_allocs} unalloc={plan.unallocated_budget_usd} vs exp={exp_allocs} unalloc={expected_plan.unallocated_budget_usd}")

    verdict = "PASS" if (evidence_ok and reasoning_ok and decision_ok) else "FAIL"
    return {
        "case_id": case_id,
        "verdict": verdict,
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "sample_alloc_match": sample_alloc_match,
        "tools_called": sorted(called_tools),
        "issues": issues,
        "notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent output CSV and traces.")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample_predictions.csv against sample_output.csv.")
    parser.add_argument("--input", type=Path, default=None, help="Input requests CSV.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Predicted output CSV to evaluate.")
    parser.add_argument("--traces-dir", type=Path, default=TRACES_DIR, help="Directory containing <case_id>.json traces.")
    parser.add_argument("--report", type=Path, default=None, help="Output markdown report path.")
    args = parser.parse_args()

    input_csv = args.input or (SAMPLE_REQUESTS_CSV if args.sample else MARKETING_REQUESTS_CSV)
    pred_csv = args.output_csv or (EVAL_DIR / "sample_predictions.csv" if args.sample else DEFAULT_OUTPUT_CSV)
    report_path = args.report or (EVAL_DIR / ("sample_evaluation.md" if args.sample else "evaluation.md"))

    if not pred_csv.exists():
        raise SystemExit(f"Predicted CSV not found: {pred_csv}")

    repo = DataRepository()
    usage_tracker = UsageTracker()
    media_inspector = MediaInspector(client=None, usage_tracker=usage_tracker)
    toolkit = CampaignToolkit(repo=repo, media_inspector=media_inspector)

    with open(input_csv, encoding="utf-8", newline="") as f:
        case_ids = [r["case_id"] for r in csv.DictReader(f)]

    preds: dict[str, CampaignPlan] = {}
    with open(pred_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            preds[row["case_id"]] = _parse_csv_row_to_plan(row)

    expected: dict[str, CampaignPlan] = {}
    if args.sample and SAMPLE_OUTPUT_CSV.exists():
        with open(SAMPLE_OUTPUT_CSV, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                expected[row["case_id"]] = _parse_csv_row_to_plan(row)

    results: list[dict[str, Any]] = []
    for cid in case_ids:
        tp = args.traces_dir / f"{cid}.json"
        trace = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        res = evaluate_case(toolkit, cid, preds.get(cid), trace, expected.get(cid))
        results.append(res)

    total = len(results)
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    ev_ok = sum(1 for r in results if r["evidence_ok"])
    rs_ok = sum(1 for r in results if r["reasoning_ok"])
    dc_ok = sum(1 for r in results if r["decision_ok"])

    lines = [
        f"# Evaluation Report ({'Sample Validation' if args.sample else 'Full Scored Run'})",
        "",
        f"- **Evaluated CSV:** `{pred_csv}`",
        f"- **Total Cases:** {total}",
        f"- **Overall Pass:** {passed}/{total} ({(passed * 100.0 / max(1, total)):.1f}%)",
        f"- **Evidence Retrieval Pass:** {ev_ok}/{total}",
        f"- **Reasoning & Grounding Pass:** {rs_ok}/{total}",
        f"- **Decision & Constraint Pass:** {dc_ok}/{total}",
    ]
    if expected:
        exact_matches = sum(1 for r in results if r["sample_alloc_match"])
        lines.append(f"- **Exact Allocation Match vs `sample_output.csv`:** {exact_matches}/{total} ({(exact_matches * 100.0 / max(1, total)):.1f}%)")

    lines.extend(
        [
            "",
            "## Per-Case Verdicts",
            "",
            "| Case ID | Verdict | Evidence | Reasoning | Decision | Tools Called | Reason / Notes |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for r in results:
        msg_parts = r["issues"] + r["notes"]
        reason = "; ".join(msg_parts).replace("|", "/") if msg_parts else "All evidence, grounding, budget, cap, and guardrail checks passed."
        tools_str = ", ".join(r.get("tools_called", [])) or "-"
        lines.append(
            f"| `{r['case_id']}` | **{r['verdict']}** | {'PASS' if r['evidence_ok'] else 'FAIL'} | "
            f"{'PASS' if r['reasoning_ok'] else 'FAIL'} | {'PASS' if r['decision_ok'] else 'FAIL'} | "
            f"`{tools_str}` | {reason} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Evaluation complete: {passed}/{total} passed. Report written to {report_path}")


if __name__ == "__main__":
    main()

