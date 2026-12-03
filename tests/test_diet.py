import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest
from menurag.diet import tag_line, tag_recipe, violates

CASES = [
    ("1 c. butter", {"dairy"}), ("1 c. peanut butter", {"nuts"}), ("1 butternut squash", set()),
    ("2 eggs", {"egg"}), ("1 eggplant", set()), ("1 tsp. cream of tartar", set()),
    ("1 can coconut milk", set()), ("2 c. flour", {"gluten"}), ("1 c. rice flour", set()),
    ("1 lb. ground beef", {"meat"}), ("1 tsp. nutmeg", set()), ("1/2 c. white wine vinegar", set()),
    ("1/2 c. white wine", {"alcohol"}), ("2 ham hocks", {"meat"}), ("1 pkg. cream cheese", {"dairy"}),
    ("2 chicken breasts", {"poultry"}), ("1 can tuna", {"fish"}), ("1 tsp. ginger", set()),
    ("1 c. cornstarch", set()), ("1 lb. shrimp", {"shellfish"}), ("2 c. whipping cream", {"dairy"}),
    ("1 c. almonds", {"nuts"}), ("2 Tbsp. Knox gelatine", {"meat"}), ("16 oz. veggie rotini", {"gluten"}),
    ("1/2 can vegetarian dinner steaks, diced", set()), ("1 lb. rice vermicelli", set()),
    ("1 pkg. refrigerated sugar cookie dough", {"gluten", "dairy", "egg"}),
    ("1 can crescent rolls", {"gluten", "dairy"}), ("1 angel food cake", {"gluten", "egg"}),
    ("3/4 c. oleo, softened", {"dairy"}), ("1 1/2 c. prepared vanilla pudding", {"dairy"}),
    ("1 rice cake", set()), ("1 box Jell-O pistachio instant pudding and pie filling", {"dairy", "nuts"}),
    ("1 pie shell", {"gluten", "dairy"}), ("1 microwaved 9-inch pastry shell", {"gluten", "dairy"}), ("1 pound cake", {"gluten", "egg", "dairy"}),     ("1 graham cracker crust", {"gluten"}), ("1 c. cornstarch", set()), ("1 to 1 1/2 lb. chuck roast, cubed", {"meat"}),
]

@pytest.mark.parametrize("line,expected", CASES)
def test_tag_line(line, expected):
    assert tag_line(line) == expected

def test_title_adds_protein_tag():
    assert "meat" in tag_recipe(["1 onion", "1 c. rice"], title="Hamburger-Vegetable Soup")

def test_steps_add_protein_tag():
    assert "meat" in tag_recipe(["1 onion"], title="Chili", steps=["Brown hamburger, onion."])

def test_title_never_adds_dairy():
    # title tagging is limited to proteins, so it cannot invent dairy/egg/gluten tags
    assert "dairy" not in tag_recipe(["1 c. water"], title="Cheese Ball")

def test_constraints():
    assert violates({"poultry"}, ["vegetarian"])
    assert violates({"egg"}, ["vegan"])
    assert not violates({"egg"}, ["vegetarian"])
    assert not violates({"gluten"}, ["vegan"])

def test_title_adds_gluten_for_pasta():
    assert "gluten" in tag_recipe(["1 onion", "1 c. broccoli"], title="Cream Vegetables With Meat And Pasta")

def test_title_still_never_adds_dairy_or_egg():
    t = tag_recipe(["1 c. water"], title="Cheese And Egg Pasta")
    assert "dairy" not in t and "egg" not in t

def test_veggie_analogue_in_ingredients_cancels_step_meat():
    t = tag_recipe(["1/2 can vegetarian dinner steaks, diced", "1 onion"], title="Vegetarian Stroganoff",
                   steps=["Add diced burger steak and cheese."])
    assert "meat" not in t

def test_real_meat_in_steps_still_counts():
    assert "meat" in tag_recipe(["1 onion"], title="Chili", steps=["Brown hamburger, onion."])

def test_steps_add_gluten_when_ingredients_incomplete():
    assert "gluten" in tag_recipe(["18 large marshmallows", "1/3 c. milk"], title="Fruit Cocktail Pie",
                                  steps=["Mix well. Pour into graham cracker crust and chill."])

def test_salad_dressing_is_egg_unless_oil_based():
    assert "egg" in tag_line("1 c. salad dressing")
    assert "egg" in tag_line("3/4 c. Miracle Whip salad dressing")
    assert "egg" not in tag_line("1 small bottle Wish-Bone Italian salad dressing")
    assert "egg" not in tag_line("1/4 c. oil and vinegar salad dressing")


def test_false_friends_found_in_label_review():
    from menurag.diet import tag_line
    assert "meat" not in tag_line("4 fish steaks")
    assert "meat" not in tag_line("canned crab meat") and "shellfish" in tag_line("canned crab meat")
    assert "meat" not in tag_line("turkey Italian sausage") and "poultry" in tag_line("turkey Italian sausage")
    assert "meat" not in tag_line("1 tsp nonfat gelatin-free yogurt")
    assert "fish" not in tag_line("gummy fish")
    assert "meat" not in tag_line("1 large Jell-O pie filling (vanilla)")
    assert "gluten" in tag_line("1 can cream of mushroom soup")


def test_judge_review_fixes():
    from menurag.diet import tag_line, tag_recipe
    assert "meat" not in tag_line("1 c. nut meats")
    assert "meat" in tag_line("1 c. marshmallows") and "meat" not in tag_line("1 jar marshmallow creme")
    assert "dairy" in tag_line("1 lb almond bark")
    assert {"egg", "dairy"} <= tag_line("cake recipe to make 4 layers")
    assert "meat" not in tag_recipe(["1 Knorr vegetarian vegetable bouillon", "carrots"], "Carrot Soup", ["Add bouillon and simmer."])
