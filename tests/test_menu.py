import sys, json
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from menurag.planner import rule_plan, llm_plan
from menurag.menu import build_menu

PARQUET = ROOT / "data" / "recipes.parquet"

def test_rule_plan_constraints():
    p = rule_plan("Create a low-fat, vegetarian 3-course dinner. Avoid using cheese or cream.")
    assert "vegetarian" in p.constraints and "dairy_free" in p.constraints

def test_rule_plan_vegan_supersedes_vegetarian():
    assert rule_plan("a vegan vegetarian dinner").constraints == ["vegan"]

def test_rule_plan_theme():
    assert rule_plan("Plan an Italian dinner party").theme == "italian"

class BadLLM:
    def chat(self, *a, **k): return "not json"

class DroppingLLM:
    def chat(self, *a, **k): return json.dumps({"constraints": [], "exclude_terms": [], "theme": "", "course_queries": {}})

def test_llm_plan_falls_back_on_garbage():
    assert rule_plan("vegan dinner").constraints == llm_plan("vegan dinner", BadLLM()).constraints

def test_llm_cannot_drop_rule_constraints():
    assert "vegan" in llm_plan("vegan dinner", DroppingLLM()).constraints

@pytest.mark.skipif(not PARQUET.exists(), reason="run scripts/ingest.py first")
def test_menu_respects_constraints():
    from menurag.retrieval import Retriever
    R = Retriever(PARQUET)
    m = build_menu("vegan gluten-free 3-course dinner", R)
    assert m.violations == [] and len(m.dishes) + len(m.missing_courses) == 3
    for d in m.dishes:
        assert not ({"meat", "poultry", "fish", "shellfish", "dairy", "egg", "gluten"} & set(d.tags))

def test_exclude_shellfish_becomes_constraint():
    assert "shellfish_free" in rule_plan("Greek dinner, no shellfish, nut-free").constraints
    assert set(["shellfish_free", "fish_free"]) <= set(rule_plan("dinner without seafood").constraints)
