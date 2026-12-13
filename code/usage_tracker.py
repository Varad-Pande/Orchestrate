"""Thread-safe token usage and cost tracking, plus usage_report.md generation."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import get_model_pricing


@dataclass
class UsageRecord:
    provider: str
    model: str
    call_type: str  # e.g., "agent_reasoning" or "vlm_inspection"
    case_id: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


@dataclass
class UsageTracker:
    records: list[UsageRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(
        self,
        *,
        provider: str,
        model: str,
        call_type: str,
        case_id: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int | None = None,
    ) -> UsageRecord:
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        tot_tok = int(total_tokens) if total_tokens is not None else (in_tok + out_tok)
        pricing = get_model_pricing(model, provider=provider)
        cost = (in_tok / 1_000_000.0) * pricing["input"] + (out_tok / 1_000_000.0) * pricing["output"]
        rec = UsageRecord(
            provider=provider,
            model=model,
            call_type=call_type,
            case_id=case_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            estimated_cost_usd=cost,
        )
        with self._lock:
            self.records.append(rec)
        return rec

    def summarize(self, num_requests: int) -> dict[str, Any]:
        with self._lock:
            recs = list(self.records)
        by_model: dict[tuple[str, str], dict[str, Any]] = {}
        total_calls = len(recs)
        total_in = 0
        total_out = 0
        total_tok = 0
        total_cost = 0.0

        for r in recs:
            key = (r.provider, r.model)
            bucket = by_model.setdefault(
                key,
                {
                    "provider": r.provider,
                    "model": r.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += r.input_tokens
            bucket["output_tokens"] += r.output_tokens
            bucket["total_tokens"] += r.total_tokens
            bucket["estimated_cost_usd"] += r.estimated_cost_usd

            total_in += r.input_tokens
            total_out += r.output_tokens
            total_tok += r.total_tokens
            total_cost += r.estimated_cost_usd

        denom = max(1, num_requests)
        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tok,
            "avg_tokens_per_request": total_tok / denom,
            "total_estimated_cost_usd": total_cost,
            "avg_cost_per_request_usd": total_cost / denom,
            "by_model": list(by_model.values()),
        }

    def write_markdown_report(self, path: Path, num_requests: int, run_label: str = "Full Scored Run") -> None:
        summary = self.summarize(num_requests)
        path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        lines = [
            f"# Token Usage and Cost Report ({run_label})",
            "",
            f"- **Generated at (UTC):** `{now_iso}`",
            f"- **Requests in run:** {summary['num_requests']}",
            f"- **Total model calls:** {summary['total_calls']}",
            f"- **Total input tokens:** {summary['total_input_tokens']:,}",
            f"- **Total output tokens:** {summary['total_output_tokens']:,}",
            f"- **Total tokens:** {summary['total_tokens']:,}",
            f"- **Average tokens per request:** {summary['avg_tokens_per_request']:,.1f}",
            f"- **Estimated total cost (USD):** ${summary['total_estimated_cost_usd']:.4f}",
            f"- **Estimated cost per request (USD):** ${summary['avg_cost_per_request_usd']:.6f}",
            "",
            "## Breakdown by Provider & Model",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for b in summary["by_model"]:
            lines.append(
                f"| {b['provider']} | `{b['model']}` | {b['calls']} | {b['input_tokens']:,} | "
                f"{b['output_tokens']:,} | {b['total_tokens']:,} | ${b['estimated_cost_usd']:.4f} |"
            )
        if not summary["by_model"]:
            lines.append("| (none) | - | 0 | 0 | 0 | 0 | $0.0000 |")
        lines.extend(
            [
                "",
                "## Pricing Basis",
                "",
                "Estimated costs are computed from API-reported `usage_metadata` token counts using configured per-1M-token rates in `config.py`.",
                "",
            ]
        )
        path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
