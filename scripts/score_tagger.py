"""Score the CURRENT diet tagger against your hand labels in eval/label_sample.csv.

Auto tags are re-read from data/recipes.parquet by recipe id, so the score always reflects the latest rules.
human_tags: space-separated tags from  meat poultry fish shellfish dairy egg gluten nuts alcohol
            write  none  if the recipe has none of them.  Rows left EMPTY are treated as not yet labelled and skipped.
"""
import pandas as pd

import re


def _words(s):  # accept spaces, ";" or "," as separators
    return re.findall(r"[a-z]+", str(s).lower())


TAGS = "meat poultry fish shellfish dairy egg gluten nuts alcohol".split()
lab = pd.read_csv("eval/label_sample.csv", encoding="utf-8-sig", dtype=str).fillna("")
lab["human_tags"] = lab["human_tags"].astype(str).str.strip().str.lower()
kb = pd.read_parquet("data/recipes.parquet").set_index("id")

lab["id"] = lab["id"].astype(int)
done = lab[lab["human_tags"] != ""].copy()
print(f"labelled rows: {len(done)} / {len(lab)}")
if len(done) < 20:
    raise SystemExit("Label more rows first (aim for all 100).")

bad_words = sorted({w for s in done["human_tags"] for w in _words(s)} - set(TAGS) - {"none"})
if bad_words:
    raise SystemExit(f"Unknown tag(s) in human_tags: {bad_words}. Allowed: {TAGS} or 'none'.")
mismatch = [i for i, t in zip(done["id"], done["title"]) if i not in kb.index or kb.loc[i, "title"] != t]
if mismatch:
    raise SystemExit(f"{len(mismatch)} rows do not match data/recipes.parquet (ids {mismatch[:5]}...). "
                     "Re-run scripts/ingest.py with the latest code, or regenerate the sample.")

done["auto"] = done["id"].map(lambda i: set(kb.loc[i, "tags"]))
done["human"] = done["human_tags"].map(lambda s: set(_words(s)) - {"none"})
print(f"\n{'tag':<10}{'precision':>10}{'recall':>8}{'human+':>8}{'auto+':>7}")
for t in TAGS:
    a = done["auto"].map(lambda x: t in x); h = done["human"].map(lambda x: t in x)
    tp = int((a & h).sum())
    p = f"{tp / a.sum():.2f}" if a.sum() else "  n/a"
    r = f"{tp / h.sum():.2f}" if h.sum() else "  n/a"
    print(f"{t:<10}{p:>10}{r:>8}{int(h.sum()):>8}{int(a.sum()):>7}")

print("\nSafety view (what matters for a dietary filter): a recipe is MISSED if a human tag is absent from the auto tags.")
missed = done[done.apply(lambda r: bool(r["human"] - r["auto"]), axis=1)]
print(f"recipes with >=1 missed tag: {len(missed)}/{len(done)}")
for _, r in missed.iterrows():
    print(f"  id {r['id']} {r['title']}: missed {sorted(r['human'] - r['auto'])} | ingredients: {r['ingredients'][:160]}")
