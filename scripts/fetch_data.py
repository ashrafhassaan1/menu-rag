"""Download the private recipes.parquet from a private Hugging Face dataset repo at startup.

The data is NOT in git or in the public Space. It lives in a private dataset repo and is fetched
with a secret token that only the Space knows (set HF_TOKEN and DATA_REPO as Space secrets/variables).

    python scripts/fetch_data.py            # no-op if data/recipes.parquet already exists
"""
import os
import shutil
from pathlib import Path

target = Path(os.environ.get("RECIPES_PARQUET", "data/recipes.parquet"))
if target.exists():
    print(f"{target} already present, nothing to fetch")
    raise SystemExit(0)

repo, token = os.environ.get("DATA_REPO"), os.environ.get("HF_TOKEN")
if not repo or not token:
    raise SystemExit("Set DATA_REPO (e.g. youruser/menu-rag-data) and HF_TOKEN, or put recipes.parquet in data/")

from huggingface_hub import hf_hub_download

path = hf_hub_download(repo_id=repo, filename="recipes.parquet", repo_type="dataset", token=token)
target.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(path, target)
print(f"fetched {repo}/recipes.parquet -> {target}")
