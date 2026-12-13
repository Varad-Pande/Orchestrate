"""Configuration and path definitions for the campaign planning agent."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"

TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"
CACHE_DIR = CODE_DIR / ".cache"

DEFAULT_OUTPUT_CSV = REPO_ROOT / "output.csv"
MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"

# Load .env from repo root first, then code/.env if present
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(CODE_DIR / ".env", override=False)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_VLM_MODEL = os.getenv("GEMINI_VLM_MODEL", GEMINI_MODEL)
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "6"))

# Approximate USD per 1M tokens for usage_report.md cost estimation
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}


def get_model_pricing(model_name: str) -> dict[str, float]:
    """Return per-1M-token USD pricing for a model, matching by prefix if needed."""
    if model_name in MODEL_PRICING_USD_PER_1M:
        return MODEL_PRICING_USD_PER_1M[model_name]
    for prefix, prices in MODEL_PRICING_USD_PER_1M.items():
        if model_name.startswith(prefix):
            return prices
    return {"input": 0.30, "output": 2.50}

