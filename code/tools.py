"""Analytical SQLite, brief, and multimodal creative tools for the campaign agent."""

from __future__ import annotations

import csv
import glob
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from config import BRIEFS_DIR, DATASET_DIR, MARKETING_REQUESTS_CSV, SAMPLE_REQUESTS_CSV
from usage_tracker import UsageTracker
from vlm_inspector import MediaInspector


def _format_ms_timestamp(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.xx matching output_json.md."""
    total_sec = ms / 1000.0
    minutes = int(total_sec // 60)
    secs = total_sec - minutes * 60
    if abs(secs - round(secs)) < 1e-6:
        return f"{minutes:02d}:{int(round(secs)):02d}"
    sec_str = f"{secs:05.2f}".rstrip("0").rstrip(".")
    return f"{minutes:02d}:{sec_str}"


class DataRepository:
    """Thread-safe read-only access to all challenge CSVs, briefs, and SQLite databases."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self._local = threading.local()
        self.requests: dict[str, dict[str, str]] = {}
        self._load_requests()
        self.brief_paths: dict[str, Path] = {}
        self._load_brief_index()

    def _load_requests(self) -> None:
        for csv_path in (SAMPLE_REQUESTS_CSV, MARKETING_REQUESTS_CSV):
            if csv_path.exists():
                with open(csv_path, encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        self.requests[row["case_id"]] = row

    def _load_brief_index(self) -> None:
        for p in sorted(glob.glob(str(BRIEFS_DIR / "*.md"))):
            path = Path(p)
            text = path.read_text(encoding="utf-8")
            m = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
            if m:
                self.brief_paths[m.group(1)] = path

    def _conn(self, db_name: str) -> sqlite3.Connection:
        conns = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        if db_name not in conns:
            db_path = (self.dataset_dir / f"{db_name}.sqlite").resolve()
            uri = f"file:{db_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conns[db_name] = conn
        return conns[db_name]

    def get_request(self, case_id: str) -> dict[str, str]:
        if case_id not in self.requests:
            raise KeyError(f"Unknown case_id: {case_id}")
        return dict(self.requests[case_id])

    def get_brief(self, campaign_id: str) -> dict[str, str]:
        path = self.brief_paths.get(campaign_id)
        if not path or not path.exists():
            return {"campaign_id": campaign_id, "brief_file": "", "content": "Campaign brief not found."}
        return {
            "campaign_id": campaign_id,
            "brief_file": path.name,
            "content": path.read_text(encoding="utf-8"),
        }


class CampaignToolkit:
    """Tool suite exposed to the Gemini agent and deterministic evaluator."""

    def __init__(self, repo: DataRepository, media_inspector: MediaInspector) -> None:
        self.repo = repo
        self.media_inspector = media_inspector

    def get_request_and_brief(self, case_id: str) -> dict[str, Any]:
        """Retrieve the marketing request parameters and the client's campaign brief."""
        req = self.repo.get_request(case_id)
        brief = self.repo.get_brief(req["campaign_id"])
        return {
            "request": {
                "case_id": req["case_id"],
                "campaign_id": req["campaign_id"],
                "question": req["question"],
                "as_of": req["as_of"],
                "decision_deadline": req["decision_deadline"],
                "budget_usd": float(req["budget_usd"]),
                "objective": req["objective"],
                "success_event": req["success_event"],
                "outcome_value_usd": float(req["outcome_value_usd"]) if req["outcome_value_usd"] else None,
                "incentive_cost_usd": float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else None,
                "secondary_metric": req["secondary_metric"],
                "secondary_operator": req["secondary_operator"],
                "secondary_limit_pct": float(req["secondary_limit_pct"]),
            },
            "campaign_brief": brief,
        }

    def query_case_scopes_and_limits(self, case_id: str, as_of: str | None = None) -> dict[str, Any]:
        """Retrieve eligible/ineligible scopes and active ad-level limits as of the cutoff date."""
        req = self.repo.get_request(case_id)
        cutoff = as_of or req["as_of"]

        cs = self.repo._conn("case_scopes")
        lim = self.repo._conn("ad_limits")

        scope_rows = [
            dict(r)
            for r in cs.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        ]
        scope_ids = [r["scope_id"] for r in scope_rows]
        active_limits: list[dict[str, Any]] = []
        limit_history: list[dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" * len(scope_ids))
            rows = [
                dict(r)
                for r in lim.execute(
                    f"""
                    SELECT * FROM ad_limits
                    WHERE scope_id IN ({ph}) AND effective_on <= ? AND reported_on <= ?
                    ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
                    """,
                    scope_ids + [cutoff, cutoff],
                ).fetchall()
            ]
            seen_pairs: set[tuple[str, str]] = set()
            for r in rows:
                limit_history.append(r)
                key = (r["scope_id"], r["ad_id"])
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    active_limits.append(r)

        return {
            "case_id": case_id,
            "as_of": cutoff,
            "eligible_scopes": [s for s in scope_rows if s["eligible"] == 1],
            "ineligible_scopes": [s for s in scope_rows if s["eligible"] == 0],
            "active_ad_limits": active_limits,
            "all_ad_limits_up_to_cutoff": limit_history,
        }

    def _latest_outcomes(self, delivery_id: str, cutoff: str) -> dict[str, dict[str, Any]]:
        out = self.repo._conn("outcome_reports")
        rows = out.execute(
            """
            SELECT * FROM outcome_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (delivery_id, cutoff),
        ).fetchall()
        latest: dict[str, dict[str, Any]] = {}
        for r in rows:
            ev = r["event"]
            if ev not in latest:
                latest[ev] = dict(r)
        return latest

    def _latest_secondary(self, delivery_id: str, cutoff: str) -> dict[str, dict[str, Any]]:
        sec = self.repo._conn("secondary_reports")
        rows = sec.execute(
            """
            SELECT * FROM secondary_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (delivery_id, cutoff),
        ).fetchall()
        latest: dict[str, dict[str, Any]] = {}
        for r in rows:
            m = r["metric"]
            if m not in latest:
                latest[m] = dict(r)
        return latest

    def _compute_placement_summary(
        self,
        *,
        ad_id: str,
        scope: dict[str, Any],
        deliveries: list[dict[str, Any]],
        req: dict[str, str],
        active_limit: dict[str, Any] | None,
    ) -> dict[str, Any]:
        objective = req["objective"]
        success_event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = float(req["secondary_limit_pct"])
        outcome_val = float(req["outcome_value_usd"]) if req["outcome_value_usd"] else None
        incentive_cost = float(req["incentive_cost_usd"]) if req["incentive_cost_usd"] else 0.0

        total_spend = round(sum(float(d["spend_usd"]) for d in deliveries), 2)
        outcome_reports = [d["primary_outcome_report"] for d in deliveries]
        sec_reports = [d["primary_secondary_report"] for d in deliveries]

        # Aggregate qualifying outcomes across deliveries for the same (ad_id, scope_id)
        if all(o is not None and o["count"] is not None for o in outcome_reports):
            total_outcomes: int | None = sum(int(o["count"]) for o in outcome_reports)
            outcome_status = "confirmed"
        elif any(o is not None and o["settles_on"] is not None for o in outcome_reports):
            total_outcomes = None
            outcome_status = "pending"
        else:
            total_outcomes = None
            outcome_status = "unavailable"

        # Primary metric computation
        if objective == "cost_per_outcome":
            if total_outcomes is None:
                primary = {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": outcome_status}
            elif total_outcomes == 0:
                primary = {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "unavailable"}
            else:
                primary = {
                    "name": "cost_per_outcome",
                    "value": round(total_spend / total_outcomes, 2),
                    "unit": "USD",
                    "status": outcome_status,
                }
        elif objective == "max_confirmed_outcomes":
            primary = {
                "name": "max_confirmed_outcomes",
                "value": float(total_outcomes) if total_outcomes is not None else None,
                "unit": "count",
                "status": outcome_status,
            }
        elif objective == "net_value":
            if total_outcomes is None or outcome_val is None:
                primary = {
                    "name": "net_value",
                    "value": None,
                    "unit": "USD",
                    "status": outcome_status if outcome_val is not None else "unavailable",
                }
                if outcome_val is None:
                    primary["note"] = (
                        "outcome_value_usd is blank in CSV; check question text and active_ad_limit.reason "
                        "for signed per-unit contribution terms or full-budget reservation rules."
                    )
            else:
                nv = total_outcomes * (outcome_val - incentive_cost) - total_spend
                primary = {
                    "name": "net_value",
                    "value": round(nv, 2),
                    "unit": "USD",
                    "status": outcome_status,
                }
                if total_spend > 0:
                    primary["net_value_per_spend_usd"] = round(nv / total_spend, 2)
        else:
            primary = {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}

        # Aggregate secondary metric across deliveries
        if all(
            s is not None and s["numerator"] is not None and s["denominator"] is not None and s["denominator"] > 0
            for s in sec_reports
        ):
            num = sum(int(s["numerator"]) for s in sec_reports)
            den = sum(int(s["denominator"]) for s in sec_reports)
            exact_pct = (num * 100.0) / den
            val_pct = round(exact_pct, 2)
            meets = (exact_pct <= sec_limit) if sec_op == "<=" else (exact_pct >= sec_limit)
            secondary = {
                "name": sec_metric,
                "value": val_pct,
                "numerator": num,
                "denominator": den,
                "unit": "percent",
                "status": "confirmed",
                "operator": sec_op,
                "limit": sec_limit,
                "meets_limit": meets,
            }
        elif any(s is not None and s["numerator"] is None and s["settles_on"] is not None for s in sec_reports):
            secondary = {
                "name": sec_metric,
                "value": None,
                "numerator": None,
                "denominator": None,
                "unit": "percent",
                "status": "pending",
                "operator": sec_op,
                "limit": sec_limit,
                "meets_limit": None,
            }
        else:
            secondary = {
                "name": sec_metric,
                "value": None,
                "numerator": None,
                "denominator": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": sec_op,
                "limit": sec_limit,
                "meets_limit": None,
            }

        scope_cap = scope["max_spend_usd"]
        effective_cap = scope_cap
        if active_limit and active_limit["max_spend_usd"] is not None:
            ad_cap = float(active_limit["max_spend_usd"])
            effective_cap = ad_cap if effective_cap is None else min(float(effective_cap), ad_cap)

        return {
            "ad_variant_id": ad_id,
            "scope_id": scope["scope_id"],
            "market": f"{scope['country']} / {scope['region']}",
            "eligible": bool(scope["eligible"]),
            "scope_max_spend_usd": scope_cap,
            "active_ad_limit": active_limit,
            "effective_max_spend_usd": effective_cap,
            "spend_usd": total_spend,
            "qualifying_outcomes": total_outcomes,
            "primary": primary,
            "secondary": secondary,
            "delivery_ids": [d["delivery_id"] for d in deliveries],
            "deliveries": deliveries,
        }

    def query_performance(self, case_id: str, as_of: str | None = None) -> dict[str, Any]:
        """Query delivery, outcome, funnel, and secondary reports up to as_of for a case."""
        req = self.repo.get_request(case_id)
        cutoff = as_of or req["as_of"]
        success_event = req["success_event"]
        sec_metric = req["secondary_metric"]

        scopes_info = self.query_case_scopes_and_limits(case_id, cutoff)
        all_scopes = {
            s["scope_id"]: s
            for s in (scopes_info["eligible_scopes"] + scopes_info["ineligible_scopes"])
        }
        active_limits_map = {
            (l["scope_id"], l["ad_id"]): l for l in scopes_info["active_ad_limits"]
        }

        dr = self.repo._conn("delivery_report")
        cs = self.repo._conn("case_scopes")
        ads_conn = self.repo._conn("ads")

        scope_ids = list(all_scopes.keys())
        deliv_rows: list[dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" * len(scope_ids))
            deliv_rows = [
                dict(r)
                for r in dr.execute(
                    f"""
                    SELECT * FROM delivery_report
                    WHERE scope_id IN ({ph}) AND delivery_date <= ?
                    ORDER BY delivery_id
                    """,
                    scope_ids + [cutoff],
                ).fetchall()
            ]

        # Also check any delivery_NNN explicitly named in the question
        referenced_ids = set(re.findall(r"\bdelivery_\d+\b", req["question"]))
        existing_ids = {d["delivery_id"] for d in deliv_rows}
        extra_delivs: list[dict[str, Any]] = []
        for did in sorted(referenced_ids - existing_ids):
            row = dr.execute(
                "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
                (did, cutoff),
            ).fetchone()
            if row:
                d = dict(row)
                sc = cs.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (d["scope_id"],)).fetchone()
                d["scope_metadata"] = dict(sc) if sc else None
                extra_delivs.append(d)

        # Also pull peer ad deliveries for the same campaign_id (where case_id IS NULL)
        peer_ads = [
            r["ad_id"]
            for r in ads_conn.execute(
                "SELECT ad_id FROM ads WHERE campaign_id = ? AND ad_source = 'peer'",
                (req["campaign_id"],),
            ).fetchall()
        ]
        peer_delivs: list[dict[str, Any]] = []
        if peer_ads:
            null_scope_map = {
                r["scope_id"]: dict(r)
                for r in cs.execute("SELECT * FROM case_scopes WHERE case_id IS NULL").fetchall()
            }
            if null_scope_map:
                ph_p = ",".join("?" * len(peer_ads))
                ph_ns = ",".join("?" * len(null_scope_map))
                for row in dr.execute(
                    f"""
                    SELECT * FROM delivery_report
                    WHERE ad_id IN ({ph_p}) AND scope_id IN ({ph_ns}) AND delivery_date <= ?
                    ORDER BY delivery_id
                    """,
                    peer_ads + list(null_scope_map.keys()) + [cutoff],
                ).fetchall():
                    d = dict(row)
                    d["scope_metadata"] = null_scope_map.get(d["scope_id"])
                    peer_delivs.append(d)

        def enrich_delivery(d: dict[str, Any]) -> dict[str, Any]:
            did = d["delivery_id"]
            outcomes = self._latest_outcomes(did, cutoff)
            secondaries = self._latest_secondary(did, cutoff)
            enriched = dict(d)
            enriched["primary_outcome_report"] = outcomes.get(success_event)
            enriched["all_outcome_reports"] = list(outcomes.values())
            enriched["primary_secondary_report"] = secondaries.get(sec_metric)
            enriched["all_secondary_reports"] = list(secondaries.values())
            return enriched

        grouped_eligible: dict[tuple[str, str], list[dict[str, Any]]] = {}
        ineligible_deliveries: list[dict[str, Any]] = []

        for raw_d in deliv_rows:
            ed = enrich_delivery(raw_d)
            sc = all_scopes[raw_d["scope_id"]]
            if sc["eligible"] == 1:
                grouped_eligible.setdefault((raw_d["ad_id"], raw_d["scope_id"]), []).append(ed)
            else:
                ed["scope_metadata"] = sc
                ineligible_deliveries.append(ed)

        eligible_placements: list[dict[str, Any]] = []
        for (ad_id, sid), dlist in sorted(grouped_eligible.items()):
            eligible_placements.append(
                self._compute_placement_summary(
                    ad_id=ad_id,
                    scope=all_scopes[sid],
                    deliveries=dlist,
                    req=req,
                    active_limit=active_limits_map.get((sid, ad_id)),
                )
            )

        return {
            "case_id": case_id,
            "as_of": cutoff,
            "objective": req["objective"],
            "success_event": success_event,
            "secondary_metric": f"{sec_metric} {req['secondary_operator']} {req['secondary_limit_pct']}%",
            "eligible_placements": eligible_placements,
            "ineligible_scope_deliveries": ineligible_deliveries,
            "referenced_extra_deliveries": [enrich_delivery(d) for d in extra_delivs],
            "peer_deliveries": [enrich_delivery(d) for d in peer_delivs],
        }

    def query_ab_tests(self, case_id: str, as_of: str | None = None) -> dict[str, Any]:
        """Retrieve completed A/B comparisons visible by as_of for deliveries in this case."""
        req = self.repo.get_request(case_id)
        cutoff = as_of or req["as_of"]
        success_event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = float(req["secondary_limit_pct"])

        cs = self.repo._conn("case_scopes")
        dr = self.repo._conn("delivery_report")
        ab = self.repo._conn("ab_tests")

        scope_rows = {
            r["scope_id"]: dict(r)
            for r in cs.execute("SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()
        }
        if not scope_rows:
            return {"case_id": case_id, "as_of": cutoff, "comparisons": []}

        ph_s = ",".join("?" * len(scope_rows))
        case_deliv_ids = {
            r["delivery_id"]
            for r in dr.execute(
                f"SELECT delivery_id FROM delivery_report WHERE scope_id IN ({ph_s}) AND delivery_date <= ?",
                list(scope_rows.keys()) + [cutoff],
            ).fetchall()
        }
        if not case_deliv_ids:
            return {"case_id": case_id, "as_of": cutoff, "comparisons": []}

        ph_d = ",".join("?" * len(case_deliv_ids))
        comp_ids = [
            r["comparison_id"]
            for r in ab.execute(
                f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph_d}) AND reported_on <= ?",
                list(case_deliv_ids) + [cutoff],
            ).fetchall()
        ]

        comparisons: list[dict[str, Any]] = []
        for cid in sorted(comp_ids):
            rows = [
                dict(r)
                for r in ab.execute(
                    "SELECT * FROM ab_tests WHERE comparison_id = ? AND reported_on <= ? ORDER BY arm_id, delivery_id",
                    (cid, cutoff),
                ).fetchall()
            ]
            arms_map: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                arms_map.setdefault(r["arm_id"], []).append(r)

            arms_summary: list[dict[str, Any]] = []
            for arm_id, arm_rows in sorted(arms_map.items()):
                arm_delivs: list[dict[str, Any]] = []
                total_spend = 0.0
                outcomes_list: list[int | None] = []
                sec_nums: list[int | None] = []
                sec_dens: list[int | None] = []

                for ar in arm_rows:
                    d_row = dr.execute("SELECT * FROM delivery_report WHERE delivery_id = ?", (ar["delivery_id"],)).fetchone()
                    if not d_row:
                        continue
                    d = dict(d_row)
                    total_spend += float(d["spend_usd"])
                    outs = self._latest_outcomes(d["delivery_id"], cutoff)
                    secs = self._latest_secondary(d["delivery_id"], cutoff)
                    po = outs.get(success_event)
                    ps = secs.get(sec_metric)
                    outcomes_list.append(int(po["count"]) if po and po["count"] is not None else None)
                    sec_nums.append(int(ps["numerator"]) if ps and ps["numerator"] is not None else None)
                    sec_dens.append(int(ps["denominator"]) if ps and ps["denominator"] is not None else None)
                    arm_delivs.append(
                        {
                            "delivery_id": d["delivery_id"],
                            "ad_id": d["ad_id"],
                            "scope_id": d["scope_id"],
                            "spend_usd": d["spend_usd"],
                            "primary_outcome_report": po,
                            "all_outcome_reports": list(outs.values()),
                            "primary_secondary_report": ps,
                        }
                    )

                pooled_outcomes = sum(x for x in outcomes_list if x is not None) if outcomes_list and all(x is not None for x in outcomes_list) else None
                pooled_cpo = round(total_spend / pooled_outcomes, 2) if pooled_outcomes and pooled_outcomes > 0 else None
                if sec_nums and all(x is not None for x in sec_nums) and all(y is not None and y > 0 for y in sec_dens):
                    sn = sum(int(x) for x in sec_nums)
                    sd = sum(int(y) for y in sec_dens)
                    exact = (sn * 100.0) / sd
                    sec_rate = round(exact, 2)
                    meets = (exact <= sec_limit) if sec_op == "<=" else (exact >= sec_limit)
                else:
                    sn, sd, sec_rate, meets = None, None, None, None

                arms_summary.append(
                    {
                        "arm_id": arm_id,
                        "assignment_method": arm_rows[0]["assignment_method"],
                        "changed_element": arm_rows[0]["changed_element"],
                        "held_fixed": arm_rows[0]["held_fixed"],
                        "reported_on": arm_rows[0]["reported_on"],
                        "pooled_spend_usd": round(total_spend, 2),
                        "pooled_qualifying_outcomes": pooled_outcomes,
                        "pooled_cost_per_outcome_usd": pooled_cpo,
                        "pooled_secondary_numerator": sn,
                        "pooled_secondary_denominator": sd,
                        "pooled_secondary_rate_pct": sec_rate,
                        "meets_secondary_limit": meets,
                        "deliveries": arm_delivs,
                    }
                )

            comparisons.append(
                {
                    "comparison_id": cid,
                    "reported_on": rows[0]["reported_on"] if rows else None,
                    "arms": arms_summary,
                }
            )

        return {"case_id": case_id, "as_of": cutoff, "comparisons": comparisons}

    def query_video_segments(
        self, case_id: str, as_of: str | None = None, delivery_ids: list[str] | None = None
    ) -> dict[str, Any]:
        """Retrieve video segment playback and CTA engagement metrics available by as_of."""
        req = self.repo.get_request(case_id)
        cutoff = as_of or req["as_of"]

        cs = self.repo._conn("case_scopes")
        dr = self.repo._conn("delivery_report")
        vid = self.repo._conn("video_segment_metrics")

        if delivery_ids:
            target_dids = list(delivery_ids)
        else:
            sids = [r["scope_id"] for r in cs.execute("SELECT scope_id FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()]
            if not sids:
                return {"case_id": case_id, "as_of": cutoff, "segments": []}
            ph = ",".join("?" * len(sids))
            target_dids = [
                r["delivery_id"]
                for r in dr.execute(
                    f"SELECT delivery_id FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                    sids + [cutoff],
                ).fetchall()
            ]

        if not target_dids:
            return {"case_id": case_id, "as_of": cutoff, "segments": []}

        ph_d = ",".join("?" * len(target_dids))
        deliv_meta = {
            r["delivery_id"]: {"ad_id": r["ad_id"], "scope_id": r["scope_id"]}
            for r in dr.execute(
                f"SELECT delivery_id, ad_id, scope_id FROM delivery_report WHERE delivery_id IN ({ph_d})",
                target_dids,
            ).fetchall()
        }
        rows = vid.execute(
            f"""
            SELECT * FROM video_segment_metrics
            WHERE delivery_id IN ({ph_d}) AND reported_on <= ?
            ORDER BY delivery_id, segment_start_ms
            """,
            target_dids + [cutoff],
        ).fetchall()

        segments = []
        for r in rows:
            item = dict(r)
            meta = deliv_meta.get(item["delivery_id"], {})
            item["ad_id"] = meta.get("ad_id")
            item["scope_id"] = meta.get("scope_id")
            start_str = _format_ms_timestamp(int(r["segment_start_ms"]))
            end_str = _format_ms_timestamp(int(r["segment_end_ms"]))
            item["timestamp_range"] = f"{start_str}–{end_str}"
            starts = int(r["playbacks_at_start"])
            clicks = r["cta_clicks"]
            item["cta_clicks_per_100_playbacks"] = round((clicks * 100.0) / starts, 2) if starts > 0 and clicks is not None else None
            segments.append(item)

        return {"case_id": case_id, "as_of": cutoff, "segments": segments}

    def inspect_creative_and_peer_ads(
        self,
        case_id: str,
        ad_ids: list[str] | None = None,
        inspect_media: bool = True,
    ) -> dict[str, Any]:
        """Inspect ad copy, CTA, and (optionally) visual/video media assets for campaign and peer ads."""
        req = self.repo.get_request(case_id)
        ads_conn = self.repo._conn("ads")
        rows = [
            dict(r)
            for r in ads_conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id",
                (req["campaign_id"],),
            ).fetchall()
        ]
        target_set = set(ad_ids) if ad_ids else None
        to_inspect = [
            r for r in rows
            if inspect_media and r["media_path"] and (target_set is None or r["ad_id"] in target_set)
        ]
        inspections: dict[str, dict[str, Any]] = {}
        if to_inspect:
            with ThreadPoolExecutor(max_workers=min(4, len(to_inspect))) as pool:
                futs = {
                    r["ad_id"]: pool.submit(self.media_inspector.inspect_asset, r["media_path"], case_id)
                    for r in to_inspect
                }
                for aid, fut in futs.items():
                    inspections[aid] = fut.result()

        results: list[dict[str, Any]] = []
        for r in rows:
            entry = dict(r)
            entry["media_inspection"] = inspections.get(r["ad_id"])
            results.append(entry)
        return {"case_id": case_id, "campaign_id": req["campaign_id"], "ads": results}
