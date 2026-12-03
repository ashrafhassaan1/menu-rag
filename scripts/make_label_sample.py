"""Write 100 random recipes for HAND-labelling. The file contains NO automatic tags (blind labelling).

    python scripts/make_label_sample.py        # -> eval/label_sample.csv
Fill the `human_tags` column, then run `python scripts/score_tagger.py`.
"""
from pathlib import Path

import pandas as pd

df = pd.read_parquet("data/recipes.parquet").sample(100, random_state=7)
out = pd.DataFrame({
    "id": df["id"], "title": df["title"],
    "ingredients": df["ingredients"].map("; ".join),
    "steps": df["steps"].map(lambda s: " ".join(s)[:700]),
    "human_tags": "",
})
Path("eval").mkdir(exist_ok=True)
out.to_csv("eval/label_sample.csv", index=False, encoding="utf-8-sig")  # BOM so Excel reads it correctly
print("wrote eval/label_sample.csv (100 rows). Fill human_tags, save as CSV, then run scripts/score_tagger.py")
