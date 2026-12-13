"""Deterministic verifier for campaign plans against dataset rules, constraints, and cutoff."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from schemas import CampaignPlan
from tools import CampaignToolkit


@dataclass
class VerificationResult:
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)


def _check_source_cutoff(toolkit: CampaignToolkit, source_id: str, as_of: str) -> str | None:
    """Return an error string if source_id has a date strictly after as_of, else None."""
    repo = toolkit.repo
    if source_id.startswith("outcome-report_"):
        row = repo._conn("outcome_reports").execute(
            "SELECT reported_on FROM outcome_reports WHERE report_id = ?", (source_id,)
        ).fetchone()
        if row and row["reported_on"] > as_of:
            return f"{source_id} has reported_on={row['reported_on']} > as_of={as_of}"
    elif source_id.startswith("secondary-report_"):
        row = repo._conn("secondary_reports").execute(
            "SELECT reported_on FROM secondary_reports WHERE report_id = ?", (source_id,)
        ).fetchone()
        if row and row["reported_on"] > as_of:
            return f"{source_id} has reported_on={row['reported_on']} > as_of={as_of}"
    elif source_id.startswith("ab-test_"):
        row = repo._conn("ab_tests").execute(
            "SELECT reported_on FROM ab_tests WHERE comparison_id = ? LIMIT 1", (source_id,)
        ).fetchone()
        if row and row["reported_on"] > as_of:
            return f"{source_id} has reported_on={row['reported_on']} > as_of={as_of}"
    elif source_id.startswith("ad-limit_"):
        row = repo._conn("ad_limits").execute(
            "SELECT effective_on, reported_on FROM ad_limits WHERE limit_id = ?", (source_id,)
        ).fetchone()
        if row and (row["reported_on"] > as_of or row["effective_on"] > as_of):
            return f"{source_id} is after as_of={as_of} (effective={row['effective_on']}, reported={row['reported_on']})"
    elif source_id.startswith("video-segment_"):
        row = repo._conn("video_segment_metrics").execute(
            "SELECT reported_on FROM video_segment_metrics WHERE segment_report_id = ?", (source_id,)
        ).fetchone()
        if row and row["reported_on"] > as_of:
            return f"{source_id} has reported_on={row['reported_on']} > as_of={as_of}"
    elif source_id.startswith("delivery_"):
        row = repo._conn("delivery_report").execute(
            "SELECT delivery_date FROM delivery_report WHERE delivery_id = ?", (source_id,)
        ).fetchone()
        if row and row["delivery_date"] > as_of:
            return f"{source_id} has delivery_date={row['delivery_date']} > as_of={as_of}"
    return None


def verify_case_plan(toolkit: CampaignToolkit, plan: CampaignPlan) -> VerificationResult:
    """Verify a CampaignPlan against budget, eligibility, caps, secondary guardrails, and cutoff."""
    errors: list[str] = []
    warnings: list[str] = []

    req_brief = toolkit.get_request_and_brief(plan.case_id)
    req = req_brief["request"]
    as_of = req["as_of"]
    budget = float(req["budget_usd"])

    scopes_info = toolkit.query_case_scopes_and_limits(plan.case_id, as_of)
    perf_info = toolkit.query_performance(plan.case_id, as_of)

    elig_scopes = {s["scope_id"]: s for s in scopes_info["eligible_scopes"]}
    all_scopes = {
        s["scope_id"]: s for s in (scopes_info["eligible_scopes"] + scopes_info["ineligible_scopes"])
    }
    active_limits = {(l["scope_id"], l["ad_id"]): l for l in scopes_info["active_ad_limits"]}
    placements = {(p["ad_variant_id"], p["scope_id"]): p for p in perf_info["eligible_placements"]}

    # 1. Budget reconciliation
    alloc_sum = sum(float(a.allocation_usd) for a in plan.allocations_json)
    unalloc = float(plan.unallocated_budget_usd)
    budget_ok = True
    if unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd cannot be negative ({unalloc}).")
        budget_ok = False
    if abs(alloc_sum + unalloc - budget) > 0.02:
        errors.append(
            f"Budget mismatch: sum(allocations)={alloc_sum} + unallocated={unalloc} != budget_usd={budget}."
        )
        budget_ok = False

    # 2. Allocation eligibility, caps, and secondary constraint checks
    elig_ok = True
    caps_ok = True
    guardrail_ok = True
    scope_totals: dict[str, float] = {}
    seen_alloc_pairs: set[tuple[str, str]] = set()

    for alloc in plan.allocations_json:
        aid = alloc.ad_variant_id
        sid = alloc.scope.scope_id
        amt = float(alloc.allocation_usd)
        if amt <= 0:
            errors.append(f"Allocation for ({aid}, {sid}) must be > 0 (got {amt}); omit unfunded placements.")
            caps_ok = False
        if (aid, sid) in seen_alloc_pairs:
            errors.append(f"Duplicate allocation entry for ({aid}, {sid}). Combine into one entry.")
            caps_ok = False
        seen_alloc_pairs.add((aid, sid))

        if sid not in all_scopes:
            errors.append(f"Scope {sid} does not belong to {plan.case_id}.")
            elig_ok = False
            continue
        if sid not in elig_scopes:
            errors.append(f"Scope {sid} is ineligible (eligible=0) and cannot receive funding.")
            elig_ok = False

        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt

        lim = active_limits.get((sid, aid))
        if lim and lim["max_spend_usd"] is not None:
            ad_cap = float(lim["max_spend_usd"])
            if amt > ad_cap + 1e-6:
                errors.append(
                    f"Allocation ${amt} for ({aid}, {sid}) exceeds active ad limit ${ad_cap} ({lim['limit_id']})."
                )
                caps_ok = False

        placement = placements.get((aid, sid))
        if placement is None:
            errors.append(f"Funded pair ({aid}, {sid}) has no eligible historical delivery by {as_of}.")
            elig_ok = False
        else:
            sec = placement["secondary"]
            if sec["status"] != "confirmed" or sec["meets_limit"] is not True:
                errors.append(
                    f"Funded pair ({aid}, {sid}) violates or has unconfirmed secondary limit "
                    f"(status={sec['status']}, value={sec['value']}, meets_limit={sec['meets_limit']})."
                )
                guardrail_ok = False
            prim = placement["primary"]
            if prim["status"] == "pending":
                errors.append(f"Funded pair ({aid}, {sid}) has a pending primary outcome as of {as_of}.")
                guardrail_ok = False

    for sid, tot in scope_totals.items():
        sc = elig_scopes.get(sid)
        if sc and sc["max_spend_usd"] is not None:
            sc_cap = float(sc["max_spend_usd"])
            if tot > sc_cap + 1e-6:
                errors.append(f"Total allocation ${tot} in scope {sid} exceeds scope cap ${sc_cap}.")
                caps_ok = False

    # 3. Decision metrics coverage & grounding
    dm_ok = True
    dm_pairs = {(d.ad_variant_id, d.scope.scope_id): d for d in plan.decision_metrics_json}
    expected_pairs = set(placements.keys())
    missing_dm = expected_pairs - set(dm_pairs.keys())
    if missing_dm:
        errors.append(
            f"decision_metrics_json is missing {len(missing_dm)} eligible placement(s): {sorted(missing_dm)[:5]}."
        )
        dm_ok = False

    for pair, dm in dm_pairs.items():
        if pair not in placements:
            continue
        truth = placements[pair]
        t_sec = truth["secondary"]
        if dm.secondary.status != t_sec["status"]:
            errors.append(
                f"decision_metrics_json secondary.status mismatch for {pair}: got {dm.secondary.status}, expected {t_sec['status']}."
            )
            dm_ok = False
        if dm.secondary.meets_limit != t_sec["meets_limit"]:
            errors.append(
                f"decision_metrics_json secondary.meets_limit mismatch for {pair}: got {dm.secondary.meets_limit}, expected {t_sec['meets_limit']}."
            )
            dm_ok = False
        if t_sec["value"] is not None and dm.secondary.value is not None:
            if abs(float(dm.secondary.value) - float(t_sec["value"])) > 0.05:
                errors.append(
                    f"decision_metrics_json secondary.value mismatch for {pair}: got {dm.secondary.value}, expected {t_sec['value']}."
                )
                dm_ok = False
        t_prim = truth["primary"]
        if t_prim["value"] is not None and dm.primary.value is not None:
            if abs(float(dm.primary.value) - float(t_prim["value"])) > 0.05:
                errors.append(
                    f"decision_metrics_json primary.value mismatch for {pair}: got {dm.primary.value}, expected {t_prim['value']}."
                )
                dm_ok = False

    # 4. Cutoff leakage check on evidence_refs and comparisons
    cutoff_ok = True
    for ref in plan.evidence_refs_json:
        err = _check_source_cutoff(toolkit, ref.source_id, as_of)
        if err:
            errors.append(f"Temporal cutoff violation in evidence_refs_json: {err}")
            cutoff_ok = False
    for cmp in plan.comparisons_json:
        if cmp.comparison_id:
            err = _check_source_cutoff(toolkit, cmp.comparison_id, as_of)
            if err:
                errors.append(f"Temporal cutoff violation in comparisons_json: {err}")
                cutoff_ok = False

    if not plan.rationale.strip():
        errors.append("rationale must be non-empty.")

    limit_reasons = " ".join(str(l.get("reason", "")) for l in scopes_info.get("active_ad_limits", [])).lower()
    combined_req = f"{req['question'].lower()} {limit_reasons}"
    if re.search(r"\$\d+.*per\s+(?:arm|proposed)", combined_req) or "media floor" in combined_req:
        proposed = [c for c in plan.comparisons_json if c.status == "proposed"]
        if not proposed:
            errors.append("Request specifies test pricing/media floor, so comparisons_json must include a status='proposed' comparison.")
        elif any(c.fits_budget is None or c.estimated_cost_usd is None for c in proposed):
            errors.append(
                "Request specifies test pricing/media floor, so the proposed comparison must include "
                "estimated_cost_usd, available_for_test_usd, and fits_budget (plus fits_deadline if a test result date is given)."
            )

    if not plan.evidence_refs_json:
        warnings.append("evidence_refs_json is empty.")

    passed = len(errors) == 0
    return VerificationResult(
        passed=passed,
        errors=errors,
        warnings=warnings,
        checks={
            "budget_reconciliation": budget_ok,
            "scope_eligibility": elig_ok,
            "spend_caps": caps_ok,
            "secondary_guardrail": guardrail_ok,
            "decision_metrics_grounding": dm_ok,
            "temporal_cutoff": cutoff_ok,
        },
    )

