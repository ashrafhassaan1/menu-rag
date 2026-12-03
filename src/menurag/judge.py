"""LLM-as-judge for generated menus.

The judge sees the request, the constraints in plain English, and each dish's title,
ingredients and the start of its instructions. It does NOT see the rule-based diet tags, so
its verdict is independent of the filter and can be compared against it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .diet import CONSTRAINTS

PLAIN = {
    "vegetarian": "vegetarian (no meat, poultry, fish or shellfish)",
    "vegan": "vegan (no animal products: no meat, fish, shellfish, dairy, eggs)",
    "pescatarian": "pescatarian (no meat or poultry; fish and shellfish allowed)",
    "dairy_free": "dairy-free (no milk, cheese, cream, butter, yogurt)",
    "egg_free": "egg-free",
    "gluten_free": "gluten-free (no wheat flour, bread, pasta, crackers, dough etc.)",
    "nut_free": "nut-free (no tree nuts or peanuts)",
    "shellfish_free": "shellfish-free",
    "fish_free": "fish-free",
    "meat_free": "no meat or poultry",
    "alcohol_free": "alcohol-free",
}

JUDGE_PROMPT = """You are a strict food-safety and menu reviewer. You receive a user request, the dietary
constraints that MUST hold, and a 3-course menu where each dish lists its real ingredients.

Judge using ONLY the ingredient lists shown. Flag an ingredient if it NORMALLY contains the restricted
item in its standard form (e.g. cookie dough has butter and eggs; mayonnaise has eggs; gelatin is animal-derived;
pasta, cake and pudding mix are not gluten-free or dairy-free). Do NOT flag plain staples just because some brand
might add something (tomato sauce, canned tomatoes, vinegar, spices, oil, plain rice or beans). A dish violates a constraint if ANY listed ingredient
breaks it (e.g. butter breaks dairy-free; cookie dough or flour breaks gluten-free; eggs break vegan).
Be literal and thorough; do not assume an ingredient is absent because it is not mentioned.
Do not flag sugar, salt, spices, oil, vinegar, plain tomato products, plain rice or beans.

Check EVERY dish separately, then give menu-level scores. Reply with JSON only:
{"dishes": [{"dish": <the dish number shown, 1, 2, 3...>, "violates": <true|false>,
             "why": "<which ingredient breaks which constraint, or 'ok'>"}, ...one entry per dish...],
 "constraint_satisfaction": <1-5, 5 = every dish satisfies every constraint; must be below 5 if any dish violates>,
 "request_fit": <1-5, does the menu match the cuisine/theme/courses the user asked for>,
 "coherence": <1-5, distinct courses that make a sensible meal>,
 "reason": "<one sentence overall>"}"""


@dataclass
class Verdict:
    violating_courses: list[str] = field(default_factory=list)
    dish_reasons: dict = field(default_factory=dict)
    constraint_satisfaction: int = 0
    request_fit: int = 0
    coherence: int = 0
    reason: str = ""
    ok: bool = True  # False if the call failed or the reply could not be parsed
    error: str = ""
    raw: str = ""
    inconsistent: bool = False  # score says fail but no dish flagged (or vice versa)


def _clamp(v) -> int:
    try:
        return max(1, min(5, int(v)))
    except (TypeError, ValueError):
        return 0


def describe_constraints(constraints: list[str]) -> str:
    return "; ".join(PLAIN.get(c, c) for c in constraints if c in CONSTRAINTS) or "none"


def format_menu(dishes) -> str:
    blocks = []
    for i, d in enumerate(dishes, 1):
        steps = " ".join(d.steps)[:300]
        blocks.append(f"Dish {i} ({d.course}): {d.title}\nIngredients: {'; '.join(d.ingredients)}\nMethod (start): {steps}")
    return "\n\n".join(blocks)


def _resolve(entry: dict, dishes) -> int | None:
    """Map one judge entry to a dish index. Tolerates numbers, 'Dish 2', '[main] Title', plain course or title."""
    n = len(dishes)
    for key in ("dish", "id", "number", "index"):
        v = entry.get(key)
        m = re.search(r"\d+", str(v)) if v is not None else None
        if m and 1 <= int(m.group()) <= n:
            return int(m.group()) - 1
    label = str(entry.get("course", entry.get("title", ""))).strip().lower()
    if label:
        for i, d in enumerate(dishes):
            if label == d.course.lower() or f"[{d.course.lower()}]" in label:
                return i
        for i, d in enumerate(dishes):
            if d.title.lower() in label or label in d.title.lower():
                return i
    return None


def _loads_lenient(text: str) -> dict:
    """json.loads, falling back to the outermost {...} block (models sometimes add prose or fences)."""
    try:
        return json.loads(text)
    except ValueError:
        i, j = text.find("{"), text.rfind("}")
        if i != -1 and j > i:
            return json.loads(text[i : j + 1])
        raise


def _truthy(v) -> bool:
    return v is True or str(v).strip().lower() in {"true", "yes", "y", "1", "violates", "violation"}


def judge_menu(request: str, constraints: list[str], dishes, llm, retries: int = 1) -> Verdict:
    user = (f"USER REQUEST: {request}\nCONSTRAINTS THAT MUST HOLD: {describe_constraints(constraints)}\n\n"
            f"MENU:\n{format_menu(dishes)}")
    canon = {x.course.lower(): x.course for x in dishes}
    last_err, raw = "", ""
    for attempt in range(retries + 1):  # a malformed reply is retried once, slightly warmer
        try:
            raw = llm.chat(JUDGE_PROMPT, user, json_mode=True, temperature=0.0 if attempt == 0 else 0.2, max_tokens=2500)
            d = _loads_lenient(raw)
            entries = [e for e in d.get("dishes", []) if isinstance(e, dict)]
            viol, why = [], {}
            resolved = [(_resolve(e, dishes), e) for e in entries]
            if entries and all(i is None for i, _ in resolved) and len(entries) == len(dishes):
                resolved = [(i, e) for i, e in enumerate(entries)]  # last resort: same order as the menu
            for i, e in resolved:
                if i is None:
                    continue
                c = dishes[i].course
                why[c] = str(e.get("why", ""))[:200]
                if _truthy(e.get("violates")):
                    viol.append(c)
            if not why:  # older/looser reply shape
                viol = [canon[str(c).strip().lower()] for c in d.get("violating_courses", []) if str(c).strip().lower() in canon]
            score = _clamp(d.get("constraint_satisfaction"))
            inconsistent = (score and score <= 2 and not viol) or (score == 5 and bool(viol))
            if viol and score > 4:  # a menu with a violating dish cannot score 5
                score = 4
            return Verdict(
                violating_courses=viol, dish_reasons=why, constraint_satisfaction=score,
                request_fit=_clamp(d.get("request_fit")), coherence=_clamp(d.get("coherence")),
                reason=str(d.get("reason", ""))[:300], raw=raw[:1200], inconsistent=bool(inconsistent))
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"[:400]
    return Verdict(ok=False, error=last_err, raw=raw[:1200])


def confusion(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs = (rule_says_violation, judge_says_violation) per dish."""
    tp = sum(r and j for r, j in pairs); fp = sum((not r) and j for r, j in pairs)
    fn = sum(r and (not j) for r, j in pairs); tn = sum((not r) and (not j) for r, j in pairs)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "agreement": round((tp + tn) / max(len(pairs), 1), 3)}
