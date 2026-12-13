"""Multi-turn Gemini tool-using agent with deterministic verification and trace logging."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from config import GEMINI_MODEL, TRACES_DIR
from prompts import SYSTEM_PROMPT, build_case_prompt
from schemas import CampaignPlan
from tools import CampaignToolkit
from usage_tracker import UsageTracker
from verifier import verify_case_plan


def _extract_json_text(raw_text: str) -> str:
    """Extract JSON object from raw model output, stripping markdown fences if present."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _build_tool_declarations() -> list[types.FunctionDeclaration]:
    """Declare the 6 analytical and multimodal creative tools for Gemini function calling."""
    return [
        types.FunctionDeclaration(
            name="get_request_and_brief",
            description="Retrieve the marketing request parameters and full client campaign brief markdown.",
            parameters_json_schema={
                "type": "object",
                "properties": {"case_id": {"type": "string", "description": "The case_id to look up."}},
                "required": ["case_id"],
            },
        ),
        types.FunctionDeclaration(
            name="query_case_scopes_and_limits",
            description="Retrieve eligible and ineligible scopes plus active ad_limits up to as_of.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "as_of": {"type": "string", "description": "YYYY-MM-DD evidence cutoff."},
                },
                "required": ["case_id"],
            },
        ),
        types.FunctionDeclaration(
            name="query_performance",
            description=(
                "Query deliveries, outcome_reports, funnel reports, and secondary_reports up to as_of, "
                "including computed primary/secondary metrics, pooled deliveries, ineligible/referenced deliveries, and peer deliveries."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "as_of": {"type": "string", "description": "YYYY-MM-DD evidence cutoff."},
                },
                "required": ["case_id"],
            },
        ),
        types.FunctionDeclaration(
            name="query_ab_tests",
            description="Retrieve completed A/B comparisons and per-arm/pooled metrics visible by as_of.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "as_of": {"type": "string", "description": "YYYY-MM-DD evidence cutoff."},
                },
                "required": ["case_id"],
            },
        ),
        types.FunctionDeclaration(
            name="query_video_segments",
            description="Retrieve video segment playback and CTA engagement metrics visible by as_of.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "as_of": {"type": "string"},
                    "delivery_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of delivery IDs to filter.",
                    },
                },
                "required": ["case_id"],
            },
        ),
        types.FunctionDeclaration(
            name="inspect_creative_and_peer_ads",
            description=(
                "Inspect ad copy, CTAs, and optionally run multimodal VLM inspection on image/video media files "
                "for campaign and peer ads."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "ad_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of specific ad_ids to inspect media for.",
                    },
                    "inspect_media": {
                        "type": "boolean",
                        "description": "True to inspect images/videos via VLM; False for copy/CTA metadata only.",
                    },
                },
                "required": ["case_id"],
            },
        ),
    ]


class CampaignAgent:
    """Tool-using Gemini campaign planning agent with self-verification and trace export."""

    def __init__(
        self,
        client: genai.Client,
        toolkit: CampaignToolkit,
        usage_tracker: UsageTracker,
        model: str = GEMINI_MODEL,
        traces_dir: Path = TRACES_DIR,
        max_tool_turns: int = 8,
        max_repair_turns: int = 2,
    ) -> None:
        self.client = client
        self.toolkit = toolkit
        self.usage_tracker = usage_tracker
        self.model = model
        self.traces_dir = traces_dir
        self.max_tool_turns = max_tool_turns
        self.max_repair_turns = max_repair_turns
        self._tool_config = types.Tool(function_declarations=_build_tool_declarations())

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "get_request_and_brief":
            return self.toolkit.get_request_and_brief(**args)
        if name == "query_case_scopes_and_limits":
            return self.toolkit.query_case_scopes_and_limits(**args)
        if name == "query_performance":
            return self.toolkit.query_performance(**args)
        if name == "query_ab_tests":
            return self.toolkit.query_ab_tests(**args)
        if name == "query_video_segments":
            return self.toolkit.query_video_segments(**args)
        if name == "inspect_creative_and_peer_ads":
            return self.toolkit.inspect_creative_and_peer_ads(**args)
        return {"error": f"Unknown tool: {name}"}

    def _generate_with_retry(
        self,
        contents: list[types.Content],
        *,
        use_tools: bool = True,
        structured_schema: Any = None,
    ) -> types.GenerateContentResponse:
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.1,
        }
        if "lite" not in self.model.lower():
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=1536)
        if use_tools:
            cfg_kwargs["tools"] = [self._tool_config]
        if structured_schema is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_schema"] = structured_schema

        config = types.GenerateContentConfig(**cfg_kwargs)
        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                return self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if "GenerateRequestsPerDay" in msg or "PerDay" in msg:
                    break
                wait = min(30.0, 2.0 ** attempt)
                time.sleep(wait)
        raise RuntimeError(f"Gemini API call failed after retries: {last_exc}") from last_exc

    def _record_usage(self, response: types.GenerateContentResponse, case_id: str, call_type: str) -> dict[str, int]:
        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
        out_tok = cand_tok + thought_tok
        tot_tok = getattr(usage, "total_token_count", None)
        self.usage_tracker.record(
            provider="google",
            model=self.model,
            call_type=call_type,
            case_id=case_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
        )
        return {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": int(tot_tok or (in_tok + out_tok))}

    def run_case(self, case_id: str, save_trace: bool = True) -> tuple[CampaignPlan, dict[str, Any]]:
        """Execute the full tool-calling, structured output, and verification loop for one case."""
        t0 = time.monotonic()
        req = self.toolkit.repo.get_request(case_id)
        trace: dict[str, Any] = {
            "case_id": case_id,
            "campaign_id": req["campaign_id"],
            "as_of": req["as_of"],
            "model": self.model,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "turns": [],
            "tool_calls": [],
            "verification_attempts": [],
            "final_plan": None,
            "status": "running",
        }

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=build_case_prompt(req))])
        ]

        raw_final_text = ""
        for turn_idx in range(self.max_tool_turns):
            resp = self._generate_with_retry(contents, use_tools=True)
            tok_info = self._record_usage(resp, case_id, "agent_reasoning")

            cand = resp.candidates[0] if resp.candidates else None
            model_content = cand.content if cand and cand.content else None
            if model_content:
                contents.append(model_content)

            fn_calls = list(resp.function_calls or [])
            trace["turns"].append(
                {
                    "turn": turn_idx + 1,
                    "phase": "tool_loop",
                    "usage": tok_info,
                    "function_calls": [{"name": fc.name, "args": dict(fc.args or {})} for fc in fn_calls],
                    "text_preview": (resp.text or "")[:500] if not fn_calls else "",
                }
            )

            if not fn_calls:
                raw_final_text = resp.text or ""
                break

            tool_response_parts: list[types.Part] = []
            for fc in fn_calls:
                fn_name = fc.name
                fn_args = dict(fc.args or {})
                result = self._dispatch_tool(fn_name, fn_args)
                trace["tool_calls"].append({"turn": turn_idx + 1, "tool": fn_name, "args": fn_args, "result": result})
                tool_response_parts.append(
                    types.Part.from_function_response(name=fn_name, response={"result": result})
                )
            contents.append(types.Content(role="user", parts=tool_response_parts))

        if not raw_final_text:
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Stop calling tools and synthesize the final CampaignPlan JSON object now from all retrieved evidence."
                        )
                    ],
                )
            )
            resp = self._generate_with_retry(contents, use_tools=False, structured_schema=CampaignPlan)
            tok_info = self._record_usage(resp, case_id, "agent_synthesis")
            raw_final_text = resp.text or ""
            if resp.candidates and resp.candidates[0].content:
                contents.append(resp.candidates[0].content)
            trace["turns"].append(
                {
                    "turn": len(trace["turns"]) + 1,
                    "phase": "forced_synthesis",
                    "usage": tok_info,
                    "text_preview": raw_final_text[:500],
                }
            )

        plan: CampaignPlan | None = None
        for repair_idx in range(self.max_repair_turns + 1):
            parse_error: str | None = None
            try:
                json_str = _extract_json_text(raw_final_text)
                parsed = json.loads(json_str)
                parsed["case_id"] = case_id
                plan = CampaignPlan.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, TypeError) as exc:
                parse_error = f"JSON/Schema validation error: {exc}"
                plan = None

            if plan is not None:
                v_res = verify_case_plan(self.toolkit, plan)
                trace["verification_attempts"].append(
                    {
                        "attempt": repair_idx + 1,
                        "passed": v_res.passed,
                        "errors": v_res.errors,
                        "warnings": v_res.warnings,
                        "checks": v_res.checks,
                    }
                )
                if v_res.passed:
                    break
                feedback = (
                    "Your campaign plan failed deterministic verification. Fix EVERY issue below while keeping all "
                    "calculations grounded in the retrieved tool outputs, then return the corrected JSON object:\n- "
                    + "\n- ".join(v_res.errors)
                )
            else:
                trace["verification_attempts"].append(
                    {
                        "attempt": repair_idx + 1,
                        "passed": False,
                        "errors": [parse_error],
                        "warnings": [],
                        "checks": {},
                    }
                )
                feedback = (
                    f"Your output could not be parsed into the required CampaignPlan JSON schema ({parse_error}). "
                    "Return ONLY a valid JSON object matching the exact CampaignPlan schema."
                )

            if repair_idx >= self.max_repair_turns:
                break

            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=feedback)]))
            resp = self._generate_with_retry(contents, use_tools=False, structured_schema=CampaignPlan)
            tok_info = self._record_usage(resp, case_id, "agent_repair")
            raw_final_text = resp.text or ""
            if resp.candidates and resp.candidates[0].content:
                contents.append(resp.candidates[0].content)
            trace["turns"].append(
                {
                    "turn": len(trace["turns"]) + 1,
                    "phase": f"repair_{repair_idx + 1}",
                    "usage": tok_info,
                    "text_preview": raw_final_text[:500],
                }
            )

        if plan is None:
            raise RuntimeError(f"Failed to produce valid CampaignPlan for {case_id}: {raw_final_text[:300]}")

        trace["final_plan"] = plan.model_dump()
        trace["duration_sec"] = round(time.monotonic() - t0, 2)
        trace["status"] = "passed" if trace["verification_attempts"][-1]["passed"] else "completed_with_warnings"

        if save_trace:
            self.traces_dir.mkdir(parents=True, exist_ok=True)
            trace_path = self.traces_dir / f"{case_id}.json"
            trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

        return plan, trace
