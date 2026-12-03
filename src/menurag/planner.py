"""Turn a free-text request into a structured plan: courses + constraints + exclusions + theme.

`rule_plan` is deterministic and needs no API key. `llm_plan` asks an LLM for the same JSON
schema and falls back to `rule_plan` on any failure, so the app never breaks on a bad response.
Dietary constraints are ALWAYS validated against the known constraint names before use.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .diet import CONSTRAINTS, CONSTRAINT_ALIASES

COURSE_WORDS = {
    "starter": ("starter", "appetizer", "soup", "salad", "antipasto", "first course"),
    "main": ("entree", "entrée", "pasta", "chicken", "beef", "fish", "curry", "stew"),
    "dessert": ("dessert", "cake", "pie", "sweet", "pudding", "cookie", "ice cream"),
}
_EXCLUDE = re.compile(r"\b(?:avoid(?:ing)?|without|no|exclude|excluding|except|hold the|skip)\s+"
                      r"([a-z][a-z \-,/]*?)(?=[.;:)]|\b(?:for|but|please|that|so|because)\b|$)", re.I)
_FILLER = re.compile(r"^(?:using|any|the|adding|use|added|all|of|a|an)\s+")
_CUISINES = ("italian", "mexican", "indian", "chinese", "french", "greek", "thai", "japanese",
             "spanish", "southern", "cajun", "mediterranean", "american")


@dataclass
class Plan:
    courses: list[str] = field(default_factory=lambda: ["starter", "main", "dessert"])
    constraints: list[str] = field(default_factory=list)
    exclude_terms: list[str] = field(default_factory=list)
    theme: str = ""
    course_queries: dict[str, str] = field(default_factory=dict)
    source: str = "rules"


def _find_constraints(q: str) -> list[str]:
    found = []
    for alias, name in CONSTRAINT_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", q) and name not in found:
            found.append(name)
    if "vegan" in found and "vegetarian" in found:
        found.remove("vegetarian")
    return found


def rule_plan(request: str) -> Plan:
    q = request.lower()
    cons = _find_constraints(q)
    ex_terms: list[str] = []
    for m in _EXCLUDE.finditer(q):
        for t in re.split(r",|/|\bor\b|\band\b", m.group(1)):
            t = t.strip(" -")
            while _FILLER.match(t):
                t = _FILLER.sub("", t).strip()
            tag_map = {"shellfish": ["shellfish_free"], "seafood": ["shellfish_free", "fish_free"],
                       "fish": ["fish_free"], "peanuts": ["nut_free"], "peanut": ["nut_free"],
                       "pork": [], "shrimp": ["shellfish_free"]}
            if t in tag_map and tag_map[t]:
                cons.extend(c for c in tag_map[t] if c not in cons)
                continue
            if not t or t in ("dairy", "gluten", "nuts", "eggs", "alcohol", "meat"):
                continue  # these are handled by tag constraints below
            ex_terms.append(t)
        for word, name in (("dairy", "dairy_free"), ("cheese", None), ("cream", None), ("gluten", "gluten_free"),
                           ("nuts", "nut_free"), ("egg", "egg_free"), ("alcohol", "alcohol_free"), ("meat", "vegetarian")):
            if re.search(rf"\b{word}s?\b", m.group(1)) and name and name not in cons:
                cons.append(name)
    # cheese / cream exclusions mean dairy for dietary purposes
    if any(t in ("cheese", "cream") for t in ex_terms) and "dairy_free" not in cons and "vegan" not in cons:
        cons.append("dairy_free")
        ex_terms = [t for t in ex_terms if t not in ("cheese", "cream")]
    theme = next((c for c in _CUISINES if c in q), "")
    courses = [c for c in ("starter", "main", "dessert")]
    plan = Plan(courses=courses, constraints=cons, exclude_terms=ex_terms, theme=theme)
    for c in courses:
        hint = [w for w in COURSE_WORDS[c] if re.search(rf"\b{w}\b", q)]
        veg = bool({"vegetarian", "vegan"} & set(cons))
        seeds = {"starter": "soup salad", "main": "bean rice vegetable potato" if veg else "chicken beef pork pasta",
                 "dessert": "cake pie cookie fruit"}
        parts = ([theme] if theme else []) + hint
        plan.course_queries[c] = " ".join(parts) or seeds[c]
        if theme and not hint:
            plan.course_queries[c] = f"{theme} {seeds[c]}"
    return plan


PLANNER_PROMPT = """Extract a menu plan from the user's request. Reply with JSON only:
{"constraints": [subset of %s],
 "exclude_terms": [specific ingredients to avoid that are not covered by the constraint names],
 "theme": "<cuisine or empty>",
 "course_queries": {"starter": "<2-5 search words>", "main": "<...>", "dessert": "<...>"}}
Do not invent constraints the user did not ask for."""


def llm_plan(request: str, llm) -> Plan:
    try:
        raw = llm.chat(PLANNER_PROMPT % sorted(CONSTRAINTS), request, json_mode=True)
        d = json.loads(raw)
        cons = [c for c in d.get("constraints", []) if c in CONSTRAINTS]
        base = rule_plan(request)
        # safety net: never let the LLM DROP a constraint the rules caught
        for c in base.constraints:
            if c not in cons:
                cons.append(c)
        plan = Plan(constraints=cons, exclude_terms=[str(t).lower() for t in d.get("exclude_terms", [])][:8],
                    theme=str(d.get("theme", ""))[:40], source="llm")
        cq = d.get("course_queries", {})
        for c in plan.courses:
            plan.course_queries[c] = str(cq.get(c) or base.course_queries[c])[:80]
        return plan
    except Exception:
        return rule_plan(request)
