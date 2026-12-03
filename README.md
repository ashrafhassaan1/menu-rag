# menu-rag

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
accuracy is measured separately on hand labels (`scripts/make_label_sample.py` -> label ->
`scripts/score_tagger.py`). Fill in the table below once done:

| tag | precision | recall |
|---|---|---|
| _TODO after hand-labelling 100 recipes_ | | |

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
- [ ] Hand-labelled tagger precision/recall (table above)
- [ ] Dense index + retrieval A/B vs BM25-only
- [x] LLM-as-judge harness (`scripts/run_judge_eval.py`): per-dish judge-vs-rules precision/recall, self vs cross-family judge. _Results: TODO after running with a key_
- [ ] Deploy (Hugging Face Spaces / Render)

Dataset: not redistributed; check its licence before publishing a public demo.
