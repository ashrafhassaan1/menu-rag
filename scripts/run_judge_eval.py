"""Judge-vs-rules evaluation (needs an API key).

For each constrained query in eval/queries.json we judge TWO menus:
  pipeline : our filtered menu (should pass)
  baseline : naive retrieval with no filter (often violates; these are natural failing examples)
and compare each judge's per-dish verdict with the rule-based diet check.

Judge models come from JUDGE_MODELS (comma-separated), each as "provider:model" (groq: / gemini:).
Use a model from a DIFFERENT family than the generator/planner (Llama), plus the same-family Llama
judge to measure self-preference. Example (PowerShell):
    $env:GROQ_API_KEY="..."; $env:GEMINI_API_KEY="..."
    $env:JUDGE_MODELS="gemini:<gemini-model>,groq:llama-3.3-70b-versatile"
    python scripts/run_judge_eval.py --limit 6      # development set (first 6 queries)
    python scripts/run_judge_eval.py --skip 6        # held-out: the other 21 queries, report THESE numbers
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from menurag.diet import violates  # noqa: E402
from menurag.judge import confusion, judge_menu  # noqa: E402
from menurag.llm import LLM  # noqa: E402
from menurag.menu import build_menu, naive_baseline  # noqa: E402
from menurag.planner import rule_plan  # noqa: E402
from menurag.retrieval import Retriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--skip", type=int, default=0); a = ap.parse_args()
    models = [m.strip() for m in os.environ.get("JUDGE_MODELS", "").split(",") if m.strip()]
    if not models:
        raise SystemExit("Set JUDGE_MODELS (e.g. gemini:<model>,groq:llama-3.3-70b-versatile) and the API keys first.")
    R = Retriever("data/recipes.parquet")
    queries = [q for q in json.load(open("eval/queries.json")) if rule_plan(q).constraints]
    queries = queries[a.skip:]  # --skip 6 = evaluate only queries NOT used while developing the rules/judge
    if a.limit:
        queries = queries[: a.limit]
    results = {m: {"pairs": [], "menu_scores": {"pipeline": [], "baseline": []}, "unparsed": 0, "calls": 0, "errors": [], "inconsistent": 0} for m in models}
    log = []
    for qi, q in enumerate(queries, 1):
        cons = rule_plan(q).constraints
        menus = {"pipeline": build_menu(q, R).dishes, "baseline": naive_baseline(q, R)}
        for kind, dishes in menus.items():
            truth = {d.course: violates(set(d.tags), cons) for d in dishes}
            for m in models:
                v = judge_menu(q, cons, dishes, LLM.from_spec(m)); r = results[m]; r["calls"] += 1
                if not v.ok:
                    r["unparsed"] += 1; r["errors"].append(v.error); continue
                r["menu_scores"][kind].append(v.constraint_satisfaction); r["inconsistent"] += int(v.inconsistent)
                for d in dishes:
                    r["pairs"].append((truth[d.course], d.course in v.violating_courses))
                log.append({"q": q, "kind": kind, "judge": m, "truth_violations": [c for c, t in truth.items() if t],
                            "judge_violations": v.violating_courses, "dish_reasons": v.dish_reasons, "inconsistent": v.inconsistent, "raw": v.raw, "scores": [v.constraint_satisfaction, v.request_fit, v.coherence],
                            "dishes": [{"course": d.course, "title": d.title, "ingredients": d.ingredients, "rule_tags": d.tags,
                                        "rule_violation": truth[d.course]} for d in dishes],
                            "reason": v.reason})
        print(f"[{qi}/{len(queries)}] {q[:60]}")
    summary = {}
    for m, r in results.items():
        ms = r["menu_scores"]; avg = lambda x: round(sum(x) / len(x), 2) if x else None
        summary[m] = {"per_dish_vs_rules": confusion(r["pairs"]), "avg_constraint_score_pipeline": avg(ms["pipeline"]),
                      "avg_constraint_score_baseline": avg(ms["baseline"]), "unparsed_replies": r["unparsed"], "calls": r["calls"],
                      "inconsistent_replies": r["inconsistent"], "first_errors": sorted(set(r["errors"]))[:3]}
    json.dump({"summary": summary, "log": log}, open("eval/results_judge.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
