"""Grounded menu generation.

Pipeline:  request -> plan -> per-course filtered retrieval -> pick one dish per course
           -> (optional) LLM writes chef notes ONLY about the chosen recipes -> verify.

Dish selection is done by retrieval + the hard diet filter, NOT by the LLM, so an LLM can
neither invent a dish nor smuggle in a forbidden ingredient. The LLM only writes prose, and
the output is re-checked against the diet rules before it is returned.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict

from .diet import violates
from .planner import Plan, llm_plan, rule_plan
from .retrieval import Hit, Retriever

NOTES_PROMPT = """You are a menu writer. For each dish below write ONE short sentence (max 25 words)
explaining why it suits the request. Use ONLY facts in the dish's ingredient list. Do not mention
any ingredient that is not listed. Reply with JSON: {"notes": {"<course>": "<sentence>"}}"""


@dataclass
class Dish:
    course: str
    recipe_id: int
    title: str
    ingredients: list[str]
    steps: list[str]
    tags: list[str]
    note: str = ""


@dataclass
class Menu:
    request: str
    plan: dict
    dishes: list[Dish] = field(default_factory=list)
    missing_courses: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _pick(hits: list[Hit], used_titles: set[str]) -> Hit | None:
    for h in hits:
        if h.title.lower() not in used_titles:
            return h
    return None


def build_menu(request: str, retriever: Retriever, llm=None, plan: Plan | None = None) -> Menu:
    plan = plan or (llm_plan(request, llm) if llm else rule_plan(request))
    menu = Menu(request=request, plan=asdict(plan))
    used: set[str] = set()
    for course in plan.courses:
        hits = retriever.search(plan.course_queries[course], k=10, course=course,
                                exclude_constraints=plan.constraints, exclude_terms=plan.exclude_terms)
        h = _pick(hits, used)
        if h is None:  # relax the course label (never the diet filter) before giving up
            hits = retriever.search(plan.course_queries[course], k=10,
                                    exclude_constraints=plan.constraints, exclude_terms=plan.exclude_terms)
            h = _pick(hits, used)
        if h is None:
            menu.missing_courses.append(course)
            continue
        used.add(h.title.lower())
        menu.dishes.append(Dish(course, h.id, h.title, h.ingredients, h.steps, h.tags))

    if llm and menu.dishes:
        try:
            payload = "\n\n".join(f"[{d.course}] {d.title}\nIngredients: {'; '.join(d.ingredients)}" for d in menu.dishes)
            notes = json.loads(llm.chat(NOTES_PROMPT, f"Request: {request}\n\n{payload}", json_mode=True))["notes"]
            for d in menu.dishes:
                d.note = str(notes.get(d.course, ""))[:240]
        except Exception:
            pass  # notes are optional; the menu itself is already complete and verified

    # final verification against the independent rule-based check
    for d in menu.dishes:
        if violates(set(d.tags), plan.constraints):
            menu.violations.append(f"{d.course}: {d.title}")
    return menu


def naive_baseline(request: str, retriever: Retriever) -> list[Dish]:
    """What the coursework notebook effectively did: retrieve the top results for the raw request text,
    with no planner, no course filter and no dietary filter. Three DISTINCT recipes, assigned to courses in order."""
    hits = retriever.search(request, k=3)
    return [Dish(c, h.id, h.title, h.ingredients, h.steps, h.tags) for c, h in zip(("starter", "main", "dessert"), hits)]
