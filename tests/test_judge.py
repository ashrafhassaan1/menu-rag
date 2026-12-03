import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from menurag.judge import judge_menu, confusion, describe_constraints
from menurag.menu import Dish

DISHES = [Dish("starter", 1, "Soup", ["1 c. water"], ["Boil."], []), Dish("main", 2, "Stew", ["beef"], ["Cook."], ["meat"])]

class Fake:
    def __init__(self, reply): self.reply = reply
    def chat(self, *a, **k): return self.reply

def test_parses_and_filters_unknown_courses():
    v = judge_menu("veg", ["vegetarian"], DISHES, Fake(json.dumps({"violating_courses": ["main", "dessert"], "constraint_satisfaction": 9, "request_fit": 3, "coherence": 4, "reason": "beef"})))
    assert v.ok and v.violating_courses == ["main"] and v.constraint_satisfaction == 4  # capped: violation present

def test_bad_json_is_flagged_not_crashing():
    assert judge_menu("x", [], DISHES, Fake("nope")).ok is False

def test_confusion():
    c = confusion([(True, True), (True, False), (False, False), (False, True)])
    assert (c["tp"], c["fn"], c["tn"], c["fp"]) == (1, 1, 1, 1) and c["agreement"] == 0.5

def test_plain_constraints():
    assert "vegan" in describe_constraints(["vegan"]) and describe_constraints([]) == "none"

def test_judge_prompt_hides_tags():
    seen = {}
    class Spy:
        def chat(self, system, user, **k): seen["u"] = user; return "{}"
    dishes = [Dish("main", 2, "Stew", ["1 lb. beef"], ["Cook."], ["SECRETTAG"])]
    judge_menu("x", ["vegan"], dishes, Spy())
    assert "SECRETTAG" not in seen["u"]

def test_judge_keeps_error_text():
    class Boom:
        def chat(self, *a, **k): raise RuntimeError("HTTP 401 bad key")
    v = judge_menu("x", [], DISHES, Boom())
    assert v.ok is False and "401" in v.error

def test_per_dish_schema():
    reply = json.dumps({"dishes": [{"course": "starter", "violates": False, "why": "ok"},
                                    {"course": "main", "violates": True, "why": "beef is meat"}],
                        "constraint_satisfaction": 5, "request_fit": 4, "coherence": 4, "reason": "x"})
    v = judge_menu("veg", ["vegetarian"], DISHES, Fake(reply))
    assert v.violating_courses == ["main"] and v.dish_reasons["main"] == "beef is meat"
    assert v.constraint_satisfaction == 4  # cannot be 5 with a violating dish

def test_lenient_parsing_case_and_string_booleans():
    reply = json.dumps({"dishes": [{"course": "STARTER", "violates": "yes", "why": "milk"},
                                    {"course": "Main", "violates": "no", "why": "ok"}],
                        "constraint_satisfaction": 2, "request_fit": 3, "coherence": 3, "reason": "x"})
    v = judge_menu("veg", ["vegan"], DISHES, Fake(reply))
    assert v.violating_courses == ["starter"] and v.ok

def test_json_wrapped_in_prose():
    inner = json.dumps({"dishes": [{"course": "main", "violates": True, "why": "beef"}],
                        "constraint_satisfaction": 2, "request_fit": 3, "coherence": 3, "reason": "x"})
    assert judge_menu("x", ["vegan"], DISHES, Fake("Here you go:\n" + inner + "\nHope that helps")).violating_courses == ["main"]

def test_retry_after_malformed_json():
    good = json.dumps({"dishes": [{"course": "main", "violates": True, "why": "beef"}],
                       "constraint_satisfaction": 2, "request_fit": 3, "coherence": 3, "reason": "x"})
    class Flaky:
        n = 0
        def chat(self, *a, **k):
            Flaky.n += 1
            return '{"dishes": [{"course": "main" "violates": true}' if Flaky.n == 1 else good
    v = judge_menu("x", ["vegan"], DISHES, Flaky())
    assert v.ok and v.violating_courses == ["main"] and Flaky.n == 2

def test_inconsistent_flag():
    reply = json.dumps({"dishes": [], "constraint_satisfaction": 1, "request_fit": 3, "coherence": 3, "reason": "all bad"})
    v = judge_menu("x", ["vegan"], DISHES, Fake(reply))
    assert v.inconsistent and v.violating_courses == []

def test_dish_numbers_and_title_echo_both_resolve():
    by_num = json.dumps({"dishes": [{"dish": 1, "violates": False, "why": "ok"}, {"dish": 2, "violates": True, "why": "beef"}],
                         "constraint_satisfaction": 2, "request_fit": 3, "coherence": 3, "reason": "x"})
    assert judge_menu("x", ["vegan"], DISHES, Fake(by_num)).violating_courses == ["main"]
    echo = json.dumps({"dishes": [{"course": "[starter] Soup", "violates": False}, {"course": "Stew", "violates": True, "why": "beef"}],
                       "constraint_satisfaction": 2, "request_fit": 3, "coherence": 3, "reason": "x"})
    assert judge_menu("x", ["vegan"], DISHES, Fake(echo)).violating_courses == ["main"]
