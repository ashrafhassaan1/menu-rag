# menu-rag

**Live demo:** https://huggingface.co/spaces/ashrafhassan/menu-rag

Constraint-aware recipe retrieval and grounded 3-course menu generation over ~160k real recipes.
Rebuilt from a university NLP assignment (RAG + LLM-as-judge) into a tested, deployable service.

**Design principle:** the LLM never decides what is safe to eat. Dish selection and dietary
filtering are deterministic (hybrid retrieval + rule-based diet tags as a hard filter). The LLM,
when enabled, only parses the request and writes short notes about already-chosen dishes.

## What changed vs. the coursework version
| | Coursework notebook | This project |
|---|---|---|
| Knowledge base | 10,291 docs decoded from token IDs (garbled, `<UNK>` dropped) | ~160k clean recipes from raw CSVs |
| Retrieval latency | ~78 s/query | ~1 ms (sparse BM25 on a precomputed sparse matrix) |
| "Avoid cheese/cream" | keywords added to the query (BM25 *rewards* them) | hard filter on diet tags |
| Query routing | if-statements written for 3 demo queries | planner (rules, optional LLM) + course-aware retrieval |
| Evaluation | 3 hand-picked demos, judges all ~5/5 | 30-query set, rule-based check vs. baseline |

## Results (eval/queries.json, 30 queries, 27 with dietary constraints)
| | Baseline (top-3 distinct results for the raw request, no filter) | Pipeline |
|---|---|---|
| Menus containing >=1 violating dish | 25 / 27 | 0 / 27 |
| Dishes violating a constraint | 58.0% | 0.0% |
| Complete 3-course menus | n/a | 30 / 30 |

**Read this caveat:** violations are measured with the same tag rules the filter uses, so the
pipeline's 0% holds *by construction*. The baseline number is the meaningful one. The tagger's own
accuracy is measured separately on a blind random sample of 100 recipes
(`scripts/make_label_sample.py` -> label -> `scripts/score_tagger.py`; labels in `eval/label_reference.csv`,
written by reading each recipe, with uncertain brand-dependent items recorded in a `maybe_tags` column):

| tag | precision | recall |
|---|---|---|
| meat | 0.85 | 1.00 |
| poultry | 1.00 | 1.00 |
| fish | 1.00 | 1.00 |
| shellfish | 1.00 | 1.00 |
| dairy | 0.95 | 0.97 |
| egg | 0.97 | 0.97 |
| gluten | 0.91 | 0.96 |
| nuts | 0.94 | 0.89 |
| alcohol | 1.00 | 0.86 |

Caveat: rules were fixed after reviewing these same 100 recipes, so treat the numbers as optimistic. Remaining
misses are mostly ingredients named only in the instructions (the tagger reads instructions for proteins and gluten only).
Meat precision is deliberately lower: marshmallow (gelatin) and bare "meat" in instructions count as meat, a strict-side choice.

## Judge evaluation (held-out: 21 queries not used to tune rules or judge prompt)
126 dishes judged per judge (21 queries x {pipeline, baseline} x 3 courses). Judges: Gemini 3.5 Flash-Lite and
gpt-oss-120b (neither is the Llama family used in the original coursework).

| | Gemini | gpt-oss-120b |
|---|---|---|
| Dishes flagged as violating: baseline | 37/63 (59%) | 39/63 (62%) |
| Dishes flagged as violating: pipeline | 2/63 (3%) | 11/63 (17%) |
| Menus with at least one flagged dish: baseline / pipeline | 19/21 / 2/21 | 19/21 / 10/21 |
| Rule-flagged violations the judge also flags | 37/37 | 37/37 |
| Judge flags that rules did not (FP vs rules, all dishes) | 2 | 13 |
| Avg constraint score (1-5), pipeline vs baseline | 4.71 vs 1.71 | 4.38 vs 2.57 |

Judge-vs-judge agreement: 89.7% (Cohen's kappa 0.78). Only 1 pipeline dish (of 63) is flagged by both judges.

"FP vs rules" is NOT judge error: each one is either a tagger miss, a judge over-reach (e.g. "tomato soup
may contain dairy"), or a genuinely ambiguous ingredient. Run `python scripts/summarize_judge.py` for the
judge-only rates and `python scripts/show_disagreements.py` to inspect each case. Most of gpt-oss's extra
pipeline flags are over-strict readings (canned tomato soup "contains dairy"); the judges are a cross-check, not ground truth.

Known limits: course labels come from title heuristics (some noise); the tagger is lexical and
conservative (some false exclusions); recipes are US home-cooking style, not a nutrition database;
"low-fat" is not enforced (no nutrition data), only dietary-restriction tags are.

## Run
    pip install -r requirements.txt
    mkdir -p data/raw && cp train.csv dev.csv test.csv data/raw/    # dataset is NOT in the repo
    python scripts/ingest.py
    python -m pytest -q tests
    python scripts/run_eval.py
    PYTHONPATH=src uvicorn menurag.api:app --port 8000               # open http://localhost:8000

Optional: set `GROQ_API_KEY` and `LLM_MODEL` (a model your key can call; run `python scripts/list_models.py`)
for LLM planning and chef notes. LLM-judge eval (PowerShell; use a judge from a different model family than `LLM_MODEL`):
    $env:LLM_API_KEY="..."; $env:JUDGE_MODELS="<other-family-model>,<same-family-model>"
    python scripts/run_judge_eval.py --limit 12      # then drop --limit for the full set
Optional dense retrieval: `python scripts/build_dense.py`.

## Roadmap
- [x] Tagger precision/recall on 100 reviewed recipes (table above)
- [ ] Dense index + retrieval A/B vs BM25-only
- [x] LLM-as-judge harness (`scripts/run_judge_eval.py`): per-dish judge-vs-rules precision/recall, self vs cross-family judge. _Results above._
- [ ] Deploy (Hugging Face Spaces / Render)

Dataset: not redistributed; check its licence before publishing a public demo.
