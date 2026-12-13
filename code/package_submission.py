"""Package code.zip and chat_transcript.zip per SUBMISSION.md and agent_trace_instructions.md."""

from __future__ import annotations

import csv
import os
import re
import shutil
import zipfile
from pathlib import Path

from config import CODE_DIR, EVAL_DIR, MARKETING_REQUESTS_CSV, REPO_ROOT, TRACES_DIR

CONVERSATION_ID = "a5f204d6-9019-4c27-939b-cc8e38ea0757"
ANTIGRAVITY_BRAIN_DIR = Path.home() / ".gemini" / "antigravity" / "brain" / CONVERSATION_ID


def _redact_secrets(text: str) -> tuple[str, int]:
    """Redact API keys and tokens from staged transcript text."""
    patterns = [
        r"AQ\.[A-Za-z0-9_\-]{20,}",
        r"AIza[0-9A-Za-z\-_]{20,}",
        r"sk-[A-Za-z0-9_\-]{20,}",
    ]
    count = 0
    redacted = text
    for pat in patterns:
        redacted, n = re.subn(pat, "[REDACTED_API_KEY]", redacted)
        count += n
    # Also redact exact GEMINI_API_KEY from .env if set
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                val = line.split("=", 1)[1].strip()
                if len(val) > 8 and val in redacted:
                    count += redacted.count(val)
                    redacted = redacted.replace(val, "[REDACTED_API_KEY]")
    return redacted, count


def build_code_zip() -> Path:
    stage = REPO_ROOT / "submission-stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    with open(MARKETING_REQUESTS_CSV, encoding="utf-8", newline="") as f:
        scored_ids = {r["case_id"] for r in csv.DictReader(f)}

    exclude_dirs = {"__pycache__", ".pytest_cache", ".cache", ".venv", "node_modules", "traces_lite_check"}
    exclude_files = {".env"}

    for root, dirs, files in os.walk(CODE_DIR):
        rel_root = Path(root).relative_to(CODE_DIR)
        dirs[:] = [d for d in dirs if d not in exclude_dirs]

        for fn in files:
            if fn in exclude_files or fn.endswith((".pyc", ".pyo")):
                continue
            rel_file = rel_root / fn
            # Exclude temporary sample/test artifacts from evaluation/
            if rel_root == Path("evaluation") and ("sample" in fn or fn.startswith("test_")):
                continue
            # Include only scored case traces in traces/
            if rel_root == Path("traces") and fn.endswith(".json"):
                cid = fn[:-5]
                if cid not in scored_ids:
                    continue
            dst = stage / rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(root) / fn, dst)

    code_zip = REPO_ROOT / "code.zip"
    if code_zip.exists():
        code_zip.unlink()

    with zipfile.ZipFile(code_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(stage).as_posix())

    shutil.rmtree(stage)
    return code_zip


def build_chat_transcript_zip() -> tuple[Path, int]:
    agent_trace_dir = REPO_ROOT / "agent-trace"
    if agent_trace_dir.exists():
        shutil.rmtree(agent_trace_dir)

    target_conv_dir = agent_trace_dir / "antigravity" / CONVERSATION_ID
    (target_conv_dir / ".system_generated" / "logs").mkdir(parents=True, exist_ok=True)

    redactions = 0
    src_transcript = ANTIGRAVITY_BRAIN_DIR / ".system_generated" / "logs" / "transcript.jsonl"
    if src_transcript.exists():
        raw = src_transcript.read_text(encoding="utf-8")
        cleaned, n = _redact_secrets(raw)
        redactions += n
        (target_conv_dir / ".system_generated" / "logs" / "transcript.jsonl").write_text(
            cleaned, encoding="utf-8", newline="\n"
        )

    agent_trace_zip = REPO_ROOT / "agent-trace.zip"
    if agent_trace_zip.exists():
        agent_trace_zip.unlink()
    with zipfile.ZipFile(agent_trace_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(agent_trace_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(REPO_ROOT).as_posix())

    chat_zip = REPO_ROOT / "chat_transcript.zip"
    if chat_zip.exists():
        chat_zip.unlink()
    with zipfile.ZipFile(chat_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(REPO_ROOT / "log.txt", "log.txt")
        zf.write(agent_trace_zip, "agent-trace.zip")

    return chat_zip, redactions


def main() -> None:
    code_zip = build_code_zip()
    chat_zip, redactions = build_chat_transcript_zip()
    print(f"Built {code_zip} ({code_zip.stat().st_size:,} bytes)")
    print(f"Built {chat_zip} ({chat_zip.stat().st_size:,} bytes), redacted {redactions} secret occurrence(s)")


if __name__ == "__main__":
    main()

