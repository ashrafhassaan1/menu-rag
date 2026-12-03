"""Build the knowledge base from the RAW cooking CSVs (not the lossy token-ID version).

    python scripts/ingest.py --data-dir data/raw --out data/recipes.parquet

Why this exists: the original notebook decoded recipes from integer IDs built on a 5%
vocabulary sample and dropped <UNK> tokens, which garbled the text. Here we keep the
original strings and add rule-based dietary tags used for hard filtering.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from menurag.diet import tag_recipe  # noqa: E402


def _load_list(s: str) -> list[str]:
    try:
        v = json.loads(s)
    except (TypeError, ValueError):
        return []
    return [str(x).strip() for x in v if str(x).strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="data/recipes.parquet")
    args = ap.parse_args()

    t0 = time.time()
    frames = []
    for split in ("train", "dev", "test"):
        df = pd.read_csv(Path(args.data_dir) / f"{split}.csv")
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    n_raw = len(df)

    df["title"] = df["Title"].fillna("").str.strip()
    df["ingredients"] = df["Ingredients"].map(_load_list)
    df["steps"] = df["Recipe"].map(_load_list)

    # drop unusable rows (no title, <2 ingredients, or no instructions)
    keep = (df["title"].str.len() > 0) & (df["ingredients"].str.len() >= 2) & (df["steps"].str.len() >= 1)
    df = df[keep].reset_index(drop=True)

    # drop joke/junk rows (e.g. ingredients "Husband; Car; Restaurant") and trivially short ones
    junk = df["ingredients"].map(lambda ing: any(re.search(r"\b(husband|wife|baby ?sitter|boyfriend|girlfriend|restaurant|mother-in-law)\b", i.lower()) for i in ing))
    short = df["steps"].map(lambda st: len(" ".join(st)) < 40)
    df = df[~junk & ~short].reset_index(drop=True)

    # drop exact duplicates on (title, ingredients)
    key = df["title"].str.lower() + "||" + df["ingredients"].map(lambda x: "|".join(sorted(x)).lower())
    df = df[~key.duplicated()].reset_index(drop=True)

    df["tags"] = [sorted(tag_recipe(ing, t, st)) for ing, t, st in zip(df["ingredients"], df["title"], df["steps"])]
    df["id"] = range(len(df))
    # text used by the lexical + dense indexes: title is repeated once to up-weight it
    df["index_text"] = df["title"] + ". " + df["title"] + ". " + df["ingredients"].map("; ".join)

    out = df[["id", "split", "title", "ingredients", "steps", "tags", "index_text"]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"raw rows {n_raw:,} -> kept {len(out):,}  ({time.time()-t0:.1f}s)  -> {args.out}")
    tag_rates = {t: round(float(out['tags'].map(lambda x, t=t: t in x).mean()) * 100, 1)
                 for t in ("meat", "poultry", "fish", "shellfish", "dairy", "egg", "gluten", "nuts", "alcohol")}
    print("tag prevalence (% of recipes):", tag_rates)


if __name__ == "__main__":
    main()
