"""Rule-based evaluation (no API key needed).

Compares, over eval/queries.json:
  baseline : top-3 distinct results for the raw request text, no filtering (what the notebook effectively did)
  pipeline : planner + course-aware retrieval + hard diet filter (menu.build_menu)
Metric: % of menus containing >=1 dish that violates the request's dietary constraints, and
% of individual dishes violating. Constraints come from the rule planner on the request text.

CAVEAT: violations are measured with the same tag rules the filter uses, so the pipeline's 0%
is by construction. The baseline number is the meaningful one, and tagger accuracy itself must
be measured separately on hand labels (scripts/make_label_sample.py).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from menurag.diet import violates  # noqa: E402
from menurag.menu import build_menu, naive_baseline  # noqa: E402
from menurag.planner import rule_plan  # noqa: E402
from menurag.retrieval import Retriever  # noqa: E402


def main() -> None:
    R = Retriever("data/recipes.parquet")
    queries = json.load(open("eval/queries.json"))
    rows = []
    for q in queries:
        plan = rule_plan(q)
        cons = plan.constraints
        base_dishes = naive_baseline(q, R)  # top-3 distinct results for the raw request, no filtering
        t = time.perf_counter()
        m = build_menu(q, R)
        lat = (time.perf_counter() - t) * 1000
        rows.append({
            "query": q, "constraints": cons,
            "base_bad": sum(violates(set(h.tags), cons) for h in base_dishes), "base_n": len(base_dishes),
            "pipe_bad": len(m.violations), "pipe_n": len(m.dishes), "pipe_missing": m.missing_courses,
            "latency_ms": round(lat, 1),
        })
    cq = [r for r in rows if r["constraints"]]
    bm = sum(r["base_bad"] > 0 for r in cq); pm = sum(r["pipe_bad"] > 0 for r in cq)
    bd = sum(r["base_bad"] for r in cq); bn = sum(r["base_n"] for r in cq)
    pd_ = sum(r["pipe_bad"] for r in cq); pn = sum(r["pipe_n"] for r in cq)
    full = sum(not r["pipe_missing"] for r in rows)
    summary = {
        "queries": len(rows), "queries_with_constraints": len(cq),
        "baseline_menus_with_violation": f"{bm}/{len(cq)}", "baseline_dish_violation_rate": round(bd / max(bn, 1), 3),
        "pipeline_menus_with_violation": f"{pm}/{len(cq)}", "pipeline_dish_violation_rate": round(pd_ / max(pn, 1), 3),
        "pipeline_complete_3_course_menus": f"{full}/{len(rows)}",
        "pipeline_mean_latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows), 1),
    }
    json.dump({"summary": summary, "rows": rows}, open("eval/results_rules.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    for r in rows:
        if r["pipe_missing"]:
            print("incomplete:", r["query"], r["pipe_missing"])


if __name__ == "__main__":
    main()
