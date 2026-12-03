"""List the model IDs your API keys can actually call (the source of truth, unlike docs/blogs).

    python scripts/list_models.py            # uses GROQ_API_KEY and/or GEMINI_API_KEY
"""
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from menurag.llm import PROVIDERS  # noqa: E402

found_any = False
for name, (base, key_env) in PROVIDERS.items():
    key = os.environ.get(key_env)
    if not key:
        print(f"[{name}] skipped: {key_env} not set"); continue
    found_any = True
    try:
        r = httpx.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        if r.status_code >= 400:
            print(f"[{name}] HTTP {r.status_code}: {r.text[:200]}"); continue
        ids = sorted(m.get("id", "").removeprefix("models/") for m in r.json().get("data", []))
        print(f"[{name}] {len(ids)} models:")
        for i in ids:
            print(f"   {name}:{i}")
    except Exception as e:
        print(f"[{name}] failed: {e}")
if not found_any:
    raise SystemExit("Set GROQ_API_KEY and/or GEMINI_API_KEY first.")
