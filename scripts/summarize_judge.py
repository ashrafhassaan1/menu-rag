"""Resume-safe summary of eval/results_judge.json (no API calls).

The rules are NOT ground truth, so "precision/recall vs rules" mixes judge errors with tagger errors.
These numbers separate them:

  1. Judge-flagged dish rate, baseline vs pipeline  (independent of our rules entirely)
  2. On pipeline dishes the rules passed: how many does each judge flag, and how many do BOTH flag.
     Both-flag dishes are the likeliest tagger misses -> print them to fix (or to hand-label).
  3. Judge-vs-judge agreement (Cohen's kappa).
"""
import json
from collections import defaultdict

log = json.load(open("eval/results_judge.json"))["log"]
judges = sorted({e["judge"] for e in log})
if len(judges) < 2:
    raise SystemExit("need >=2 judges in the log")

cell = {}   # (q, kind, course) -> {judge: flagged}
info = {}
for e in log:
    for d in e["dishes"]:
        k = (e["q"], e["kind"], d["course"])
        info[k] = d
        cell.setdefault(k, {})[e["judge"]] = d["course"] in e["judge_violations"]
cell = {k: v for k, v in cell.items() if len(v) == len(judges)}  # dishes every judge scored

def rate(keys, fn):
    keys = list(keys)
    return f"{sum(fn(k) for k in keys)}/{len(keys)} ({sum(fn(k) for k in keys) / max(len(keys), 1):.0%})"

print("== 1. Dishes flagged as violating, by menu type ==")
for kind in ("baseline", "pipeline"):
    ks = [k for k in cell if k[1] == kind]
    row = "  ".join(f"{j.split(':')[0]}: {rate(ks, lambda k, j=j: cell[k][j])}" for j in judges)
    both = rate(ks, lambda k: all(cell[k].values()))
    print(f"  {kind:9} {row}  | all judges: {both}")

print("\n== 1b. Menus with >=1 flagged dish, by menu type ==")
for kind in ("baseline", "pipeline"):
    menus = defaultdict(list)
    for k in cell:
        if k[1] == kind:
            menus[k[0]].append(k)
    row = "  ".join(f"{j.split(':')[0]}: {sum(any(cell[k][j] for k in ks) for ks in menus.values())}/{len(menus)}" for j in judges)
    print(f"  {kind:9} {row}")

print("\n== 2. Pipeline dishes the RULES passed but judges flagged (possible tagger misses) ==")
pp = [k for k in cell if k[1] == "pipeline" and not info[k]["rule_violation"]]
for j in judges:
    print(f"  {j}: {rate(pp, lambda k, j=j: cell[k][j])}")
both = [k for k in pp if all(cell[k].values())]
print(f"  flagged by ALL judges: {len(both)}")
for k in both:
    print(f"    - [{k[0]}] {info[k]['title']}: {'; '.join(info[k]['ingredients'])[:200]}")

print("\n== 3. Judge-vs-judge agreement (all dishes) ==")
a, b = judges[0], judges[1]
n = len(cell)
tt = sum(v[a] and v[b] for v in cell.values()); ff = sum((not v[a]) and (not v[b]) for v in cell.values())
po = (tt + ff) / n
pa, pb = sum(v[a] for v in cell.values()) / n, sum(v[b] for v in cell.values()) / n
pe = pa * pb + (1 - pa) * (1 - pb)
kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
print(f"  {a} vs {b}: raw agreement {po:.1%}, Cohen's kappa {kappa:.2f}  (n={n} dishes)")

print("\n== 4. Rules vs judge CONSENSUS (both judges say violation) ==")
tp = sum(info[k]["rule_violation"] and all(cell[k].values()) for k in cell)
fn = sum(info[k]["rule_violation"] and not all(cell[k].values()) for k in cell)
fp = sum((not info[k]["rule_violation"]) and all(cell[k].values()) for k in cell)
print(f"  rules flag & both judges flag: {tp} | rules flag, not both judges: {fn} | judges both flag, rules pass: {fp}")
