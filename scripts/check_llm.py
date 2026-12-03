"""One-call connectivity check for each judge model. Run this BEFORE run_judge_eval.py.

    python scripts/check_llm.py            # checks every entry in JUDGE_MODELS
Prints the model's raw reply, or the exact error (bad key / wrong model name / blocked / empty reply).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from menurag.llm import LLM  # noqa: E402

specs = [m.strip() for m in os.environ.get("JUDGE_MODELS", "").split(",") if m.strip()]
if not specs:
    raise SystemExit("Set JUDGE_MODELS first, e.g. gemini:<model>,groq:llama-3.3-70b-versatile")
for spec in specs:
    try:
        out = LLM.from_spec(spec).chat('Reply with exactly this JSON: {"ok": true}', "ping", json_mode=True, max_tokens=2000)
        print(f"OK    {spec}: {out[:120]!r}")
    except Exception as e:
        print(f"FAIL  {spec}: {e}")
