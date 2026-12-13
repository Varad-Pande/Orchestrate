"""CLI entry point to run the Gemini campaign agent across marketing requests and produce output.csv."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai

from agent import CampaignAgent, RateLimiter
from config import (
    DEFAULT_OUTPUT_CSV,
    EVAL_DIR,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_VLM_MODEL,
    LLM_PROVIDER,
    MARKETING_REQUESTS_CSV,
    MAX_WORKERS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_VLM_MODEL,
    SAMPLE_REQUESTS_CSV,
    TRACES_DIR,
)
from schemas import CampaignPlan
from tools import CampaignToolkit, DataRepository
from usage_tracker import UsageTracker
from vlm_inspector import MediaInspector

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _clean_num(val: float | int) -> float | int:
    if isinstance(val, float) and val.is_integer():
        return int(val)
    return val


def _serialize_creative_rec(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ad_variant_id": item.get("ad_variant_id"),
        "element": item["element"],
        "proposed_change": item["proposed_change"],
    }
    for k in ("reference", "reason", "source_id"):
        if item.get(k) is not None:
            out[k] = item[k]
    return out


def _serialize_comparison(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": item["status"],
        "comparison_id": item.get("comparison_id"),
        "arms": item["arms"],
        "varied": item["varied"],
        "held_fixed": item["held_fixed"],
    }
    for k in ("finding", "decision_rule", "estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
        if item.get(k) is not None:
            out[k] = item[k]
    return out


def _serialize_decision_metric(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ad_variant_id": item["ad_variant_id"],
        "scope": item["scope"],
    }
    if item.get("spend_usd") is not None:
        out["spend_usd"] = item["spend_usd"]
    if item.get("qualifying_outcomes") is not None:
        out["qualifying_outcomes"] = item["qualifying_outcomes"]
    out["primary"] = item["primary"]
    sec = dict(item["secondary"])
    if sec.get("numerator") is None:
        sec.pop("numerator", None)
    if sec.get("denominator") is None:
        sec.pop("denominator", None)
    out["secondary"] = sec
    return out


def plan_to_csv_row(plan: CampaignPlan) -> dict[str, Any]:
    """Serialize a CampaignPlan into compact single-line JSON cells matching output.csv."""
    d = plan.model_dump()
    allocs = [
        {
            "ad_variant_id": a["ad_variant_id"],
            "scope": a["scope"],
            "allocation_usd": _clean_num(a["allocation_usd"]),
        }
        for a in d["allocations_json"]
    ]
    dms = [_serialize_decision_metric(m) for m in d["decision_metrics_json"]]
    crs = [_serialize_creative_rec(c) for c in d["creative_recommendations_json"]]
    cmps = [_serialize_comparison(c) for c in d["comparisons_json"]]
    evs = [{"source_id": e["source_id"], "detail": e["detail"]} for e in d["evidence_refs_json"]]

    return {
        "case_id": d["case_id"],
        "allocations_json": json.dumps(allocs, separators=(",", ":"), ensure_ascii=False),
        "unallocated_budget_usd": _clean_num(d["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps(dms, separators=(",", ":"), ensure_ascii=False),
        "creative_recommendations_json": json.dumps(crs, separators=(",", ":"), ensure_ascii=False),
        "comparisons_json": json.dumps(cmps, separators=(",", ":"), ensure_ascii=False),
        "evidence_refs_json": json.dumps(evs, separators=(",", ":"), ensure_ascii=False),
        "rationale": d["rationale"].replace("\r\n", " ").replace("\n", " ").strip(),
    }


def load_case_ids(csv_path: Path, cases_filter: list[str] | None, limit: int | None) -> list[str]:
    with open(csv_path, encoding="utf-8", newline="") as f:
        ids = [r["case_id"] for r in csv.DictReader(f)]
    if cases_filter:
        allowed = set(cases_filter)
        ids = [cid for cid in ids if cid in allowed]
    if limit is not None:
        ids = ids[:limit]
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Gemini campaign planning agent.")
    parser.add_argument("--sample", action="store_true", help="Run on dataset/sample_marketing_requests.csv instead.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path (default: output.csv at repo root).")
    parser.add_argument("--traces-dir", type=Path, default=TRACES_DIR, help="Directory for per-case JSON traces.")
    parser.add_argument("--cases", type=str, default=None, help="Comma-separated case_ids to run.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of cases to run.")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Parallel worker threads.")
    parser.add_argument("--rpm", type=float, default=0.0, help="Optional max requests per minute pacing (0 = unlimited).")
    parser.add_argument("--provider", type=str, default=LLM_PROVIDER, choices=["gemini", "ollama"], help="LLM provider.")
    parser.add_argument("--model", type=str, default=None, help="Model name override.")
    parser.add_argument("--vlm-model", type=str, default=None, help="VLM model name override.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing passing traces if present.")
    parser.add_argument(
        "--best-effort",
        action="store_true",
        help="Write completed rows and exit 0 even if some cases fail (e.g. daily quota exhaustion).",
    )
    args = parser.parse_args()

    provider = args.provider.lower()
    if provider == "gemini":
        if not GEMINI_API_KEY:
            raise SystemExit(
                "GEMINI_API_KEY is not set. Set GEMINI_API_KEY in your environment or .env before running code/main.py."
            )
        client = genai.Client(api_key=GEMINI_API_KEY)
        model_name = args.model or GEMINI_MODEL
        vlm_model_name = args.vlm_model or GEMINI_VLM_MODEL
    else:
        client = None
        model_name = args.model or OLLAMA_MODEL
        vlm_model_name = args.vlm_model or OLLAMA_VLM_MODEL

    input_csv = SAMPLE_REQUESTS_CSV if args.sample else MARKETING_REQUESTS_CSV
    output_csv = args.output or (DEFAULT_OUTPUT_CSV if not args.sample else EVAL_DIR / "sample_predictions.csv")
    cases_filter = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    case_ids = load_case_ids(input_csv, cases_filter, args.limit)

    repo = DataRepository()
    usage_tracker = UsageTracker()
    rate_limiter = RateLimiter(rpm=args.rpm)
    media_inspector = MediaInspector(
        client=client,
        usage_tracker=usage_tracker,
        model=vlm_model_name,
        provider=provider,
        ollama_base_url=OLLAMA_BASE_URL,
        rate_limiter=rate_limiter,
    )
    toolkit = CampaignToolkit(repo=repo, media_inspector=media_inspector)
    agent = CampaignAgent(
        client=client,
        toolkit=toolkit,
        usage_tracker=usage_tracker,
        model=model_name,
        traces_dir=args.traces_dir,
        provider=provider,
        ollama_base_url=OLLAMA_BASE_URL,
        rate_limiter=rate_limiter,
    )

    plans_by_id: dict[str, CampaignPlan] = {}
    pending_ids: list[str] = []

    if args.resume:
        for cid in case_ids:
            tp = args.traces_dir / f"{cid}.json"
            if tp.exists():
                try:
                    data = json.loads(tp.read_text(encoding="utf-8"))
                    if data.get("status") == "passed" and data.get("final_plan"):
                        plans_by_id[cid] = CampaignPlan.model_validate(data["final_plan"])
                        # Replay recorded token usage into usage_tracker if resuming
                        for t in data.get("turns", []):
                            u = t.get("usage", {})
                            usage_tracker.record(
                                provider="google",
                                model=data.get("model", args.model),
                                call_type=t.get("phase", "agent_reasoning"),
                                case_id=cid,
                                input_tokens=u.get("input_tokens", 0),
                                output_tokens=u.get("output_tokens", 0),
                                total_tokens=u.get("total_tokens"),
                            )
                        continue
                except Exception:
                    pass
            pending_ids.append(cid)
    else:
        pending_ids = list(case_ids)

    print(f"Processing {len(case_ids)} cases ({len(pending_ids)} pending, {len(plans_by_id)} resumed) with {args.workers} workers...")
    errors: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(agent.run_case, cid, True): cid for cid in pending_ids}
        done_count = len(plans_by_id)
        for fut in as_completed(futures):
            cid = futures[fut]
            done_count += 1
            try:
                plan, trace = fut.result()
                plans_by_id[cid] = plan
                if done_count % 10 == 0 or done_count == len(case_ids):
                    print(f"[{done_count}/{len(case_ids)}] {cid}: {trace['status']} ({trace.get('duration_sec', 0)}s)")
            except Exception as exc:
                err_msg = str(exc)
                errors.append((cid, err_msg))
                print(f"[{done_count}/{len(case_ids)}] {cid}: ERROR - {err_msg[:220]}")
                if args.best_effort and ("GenerateRequestsPerDay" in err_msg or "PerDay" in err_msg):
                    print("Daily quota reached; cancelling remaining queued cases and saving completed rows...")
                    for rem_fut in futures:
                        rem_fut.cancel()
                    break

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for cid in case_ids:
            if cid in plans_by_id:
                writer.writerow(plan_to_csv_row(plans_by_id[cid]))

    run_label = "Sample Validation Run" if args.sample else "Full Scored Run"
    usage_report_path = EVAL_DIR / ("sample_usage_report.md" if args.sample else "usage_report.md")
    usage_tracker.write_markdown_report(usage_report_path, num_requests=len(case_ids), run_label=run_label)

    print(f"Wrote {len(plans_by_id)}/{len(case_ids)} rows to {output_csv}")
    print(f"Wrote token usage report to {usage_report_path}")
    if errors and not args.best_effort:
        raise SystemExit(f"{len(errors)} case(s) failed: {errors[:5]}")


if __name__ == "__main__":
    main()

