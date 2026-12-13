"""Multimodal VLM inspection for creative images (.jpg/.png) and videos (.mp4) via Gemini."""

from __future__ import annotations

import base64
import mimetypes
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import types

from config import DATASET_DIR, GEMINI_VLM_MODEL, OLLAMA_BASE_URL, OLLAMA_VLM_MODEL
from usage_tracker import UsageTracker

_VLM_PROMPT = """Inspect this marketing creative asset carefully for a performance marketing analyst.
Provide a concise, factual visual breakdown covering:
1. Main subject, products shown, and exact counts/composition (e.g., 1 cup vs 2 cups, specific product model/color).
2. All visible on-screen text, overlays, captions, prices, offers, disclaimers, or location/store names verbatim.
3. For videos: key scene transitions with approximate MM:SS–MM:SS timestamps from the start of the video, noting when the product demo, key workflow, or CTA appears.
4. Any visual clarity issues, misleading cues, or mismatch risks (e.g., fine print, unclear steps, delayed hook).

Keep the description strictly grounded in what is directly visible or audible in the asset."""


class MediaInspector:
    """Inspects ad creative assets with Gemini multimodal VLM and caches results per run."""

    def __init__(
        self,
        client: genai.Client | None,
        usage_tracker: UsageTracker,
        model: str = GEMINI_VLM_MODEL,
        provider: str = "gemini",
        ollama_base_url: str = OLLAMA_BASE_URL,
        rate_limiter: Any = None,
    ) -> None:
        self.client = client
        self.usage_tracker = usage_tracker
        self.model = model
        self.provider = provider
        self.ollama_base_url = ollama_base_url
        self.rate_limiter = rate_limiter
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()
        self._asset_locks: dict[str, threading.Lock] = {}

    def _get_asset_lock(self, key: str) -> threading.Lock:
        with self._lock:
            if key not in self._asset_locks:
                self._asset_locks[key] = threading.Lock()
            return self._asset_locks[key]

    def inspect_asset(self, media_rel_path: str, case_id: str = "unknown") -> dict[str, Any]:
        if not media_rel_path:
            return {"media_path": "", "status": "no_media", "visual_summary": "Text-only ad with no attached media file."}

        with self._lock:
            if media_rel_path in self._cache:
                return {
                    "media_path": media_rel_path,
                    "status": "ok_cached",
                    "visual_summary": self._cache[media_rel_path],
                }

        asset_lock = self._get_asset_lock(media_rel_path)
        with asset_lock:
            with self._lock:
                if media_rel_path in self._cache:
                    return {
                        "media_path": media_rel_path,
                        "status": "ok_cached",
                        "visual_summary": self._cache[media_rel_path],
                    }

            full_path = DATASET_DIR / media_rel_path
            if not full_path.exists():
                return {
                    "media_path": media_rel_path,
                    "status": "missing_file",
                    "visual_summary": f"Media file not found at {media_rel_path}.",
                }

            if self.provider == "ollama":
                ext = full_path.suffix.lower()
                if ext in (".mp4", ".mov", ".webm"):
                    return {
                        "media_path": media_rel_path,
                        "status": "video_metadata_only",
                        "visual_summary": (
                            f"Local Ollama mode: raw video file {media_rel_path} ({full_path.stat().st_size} bytes) "
                            "cannot be decoded directly by image-only local VLM; rely on video_segment_metrics and ad copy."
                        ),
                    }
                if not self.model:
                    return {
                        "media_path": media_rel_path,
                        "status": "no_vlm_model",
                        "visual_summary": "No Ollama VLM model configured; inspect ad copy and metrics.",
                    }
                try:
                    b64_img = base64.b64encode(full_path.read_bytes()).decode("ascii")
                    with httpx.Client(timeout=180.0) as hclient:
                        resp = hclient.post(
                            f"{self.ollama_base_url}/api/chat",
                            json={
                                "model": self.model,
                                "stream": False,
                                "options": {"temperature": 0.1},
                                "messages": [{"role": "user", "content": _VLM_PROMPT, "images": [b64_img]}],
                            },
                        )
                        resp.raise_for_status()
                        data = resp.json()
                    in_tok = int(data.get("prompt_eval_count") or 0)
                    out_tok = int(data.get("eval_count") or 0)
                    self.usage_tracker.record(
                        provider="ollama",
                        model=self.model,
                        call_type="vlm_inspection",
                        case_id=case_id,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                    )
                    summary = (data.get("message", {}).get("content") or "").strip() or "No visual summary returned."
                    with self._lock:
                        self._cache[media_rel_path] = summary
                    return {"media_path": media_rel_path, "status": "ok", "visual_summary": summary}
                except Exception as exc:
                    return {
                        "media_path": media_rel_path,
                        "status": "error",
                        "visual_summary": f"Ollama VLM inspection failed: {exc}",
                    }

            if self.client is None:
                return {
                    "media_path": media_rel_path,
                    "status": "no_client",
                    "visual_summary": "Gemini client not initialized; VLM inspection skipped.",
                }

            mime_type, _ = mimetypes.guess_type(str(full_path))
            if not mime_type:
                ext = full_path.suffix.lower()
                mime_type = "video/mp4" if ext == ".mp4" else "image/jpeg"

            raw_bytes = full_path.read_bytes()
            try:
                response = None
                last_exc: Exception | None = None
                for attempt in range(4):
                    try:
                        if self.rate_limiter is not None:
                            self.rate_limiter.wait()
                        response = self.client.models.generate_content(
                            model=self.model,
                            contents=[
                                types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                                _VLM_PROMPT,
                            ],
                            config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=700),
                        )
                        break
                    except Exception as exc:
                        last_exc = exc
                        msg = str(exc)
                        if "GenerateRequestsPerDay" in msg or "PerDay" in msg:
                            raise
                        m = re.search(r"retryDelay[\"']?\s*[:=]\s*[\"']?(\d+(?:\.\d+)?)s", msg)
                        delay = float(m.group(1)) + 2.0 if m else min(30.0, 2.0 ** attempt)
                        time.sleep(min(70.0, delay))
                if response is None:
                    raise RuntimeError(f"VLM failed after retries: {last_exc}")
                usage = getattr(response, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
                out_tok = cand_tok + thought_tok
                tot_tok = getattr(usage, "total_token_count", None)
                self.usage_tracker.record(
                    provider="google",
                    model=self.model,
                    call_type="vlm_inspection",
                    case_id=case_id,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                )
                summary = (response.text or "").strip() or "No visual summary returned."
                with self._lock:
                    self._cache[media_rel_path] = summary
                return {
                    "media_path": media_rel_path,
                    "status": "ok",
                    "visual_summary": summary,
                }
            except Exception as exc:
                return {
                    "media_path": media_rel_path,
                    "status": "error",
                    "visual_summary": f"VLM inspection failed: {exc}",
                }

