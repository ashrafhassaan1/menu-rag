"""Print every dish where the rules and the judges disagree, so each one can be diagnosed by eye.

    python scripts/show_disagreements.py

Groups:
  A. rules say OK, judge(s) say VIOLATION  -> usually a tagger miss (a real bug in diet.py) or a judge mistake
  B. rules say VIOLATION, judge(s) say OK  -> judge miss, or a false positive in the rules (title/step tagging is strict)
A dish flagged by ALL judges in group A is the most likely tagger bug.
"""
import json
from collections import defaultdict

log = json.load(open("eval/results_judge.json"))["log"]
if not log or "dishes" not in log[0]:
    raise SystemExit("Re-run scripts/run_judge_eval.py first: this log has no dish details.")
judges = sorted({e["judge"] for e in log})
seen = defaultdict(dict)  # (query, kind, course) -> {judge: flagged}, plus dish info
info = {}
reasons = defaultdict(dict)
raws = defaultdict(dict)
for e in log:
    for d in e["dishes"]:
        k = (e["q"], e["kind"], d["course"])
        info[k] = d
        seen[k][e["judge"]] = d["course"] in e["judge_violations"]
        raws[k][e["judge"]] = e.get("raw", "")
        reasons[k][e["judge"]] = (e.get("dish_reasons") or {}).get(d["course"]) or e["reason"]
A, B = [], []
for k, flags in seen.items():
    rule = info[k]["rule_violation"]
    flagged = [j for j, f in flags.items() if f]
    if not rule and flagged:
        A.append((len(flagged), k, flagged))
    if rule and len(flagged) < len(flags):
        B.append((len(flags) - len(flagged), k, [j for j, f in flags.items() if not f]))

def show(title, rows):
    print(f"\n==== {title}  ({len(rows)} dishes) ====")
    for n, k, who in sorted(rows, key=lambda r: -r[0]):
        q, kind, course = k; d = info[k]
        print(f"\n[{kind}] {q}  |  {course}: {d['title']}")
        print("  ingredients:", "; ".join(d["ingredients"])[:420])
        print("  rule tags  :", d["rule_tags"], "| judges that disagree with rules:", who)
        for j in who:
            print(f"  {j}: {reasons[k][j][:200]}")
            if not any(d["course"] in (e.get("dish_reasons") or {}) for e in log if e["q"] == q and e["kind"] == kind and e["judge"] == j):
                print(f"     (no per-dish verdict parsed) raw: {raws[k][j][:500]!r}")

show("A. Rules OK, judge says VIOLATION (possible tagger misses)", A)
show("B. Rules say VIOLATION, judge says OK (judge miss or over-strict rule)", B)
