"""Rule-based dietary tagging of ingredient lines.

Used for (1) hard-filtering retrieval results against exclusion constraints and
(2) an *independent* ground-truth check when evaluating generated menus, so the
LLM judge is never the only source of truth for constraint satisfaction.

Tags are conservative: a recipe is flagged if ANY ingredient line matches.
"""
from __future__ import annotations

import re

# tag -> (positive words, false-friend phrases that should NOT count as a match)
_LEXICON: dict[str, tuple[list[str], list[str]]] = {
    "meat": (
        ["beef", "steak", "veal", "lamb", "mutton", "pork", "bacon", "ham", "sausage", "pepperoni",
         "salami", "prosciutto", "chorizo", "hot dog", "frankfurter", "bologna", "lard", "suet",
         "venison", "rabbit", "ground meat", "hamburger", "meatball", "brisket", "ribs",
         "corned beef", "pastrami", "gelatin", "gelatine", "jello", "jell-o", "bouillon", "chuck", "sirloin",
         "tenderloin", "pot roast", "round steak", "ground round", "oxtail", "liver", "giblet",
         "ribeye", "t-bone", "hock", "marshmallow", "pigs in a blanket", "bratwurst", "kielbasa", "meat"],
        ["hamburger bun", "graham", "meatless", "vegetable bouillon", "vegetable gelatin",
         "agar", "vegetarian bouillon", "veggie bouillon", "meat substitute", "meat alternative",
         "meat-free", "liver-free", "vegetarian dinner steak", "vegetarian steak", "veggie steak",
         "veggie burger", "vegetarian burger", "vegetarian sausage", "veggie sausage", "vegetarian bacon",
         "veggie bacon", "veggie crumble", "vegetarian hot dog", "veggie dog", "vegetarian ground",
         "instant pudding", "pudding and pie filling", "pudding mix", "pie filling mix",
         "nut meat", "nuts meat", "marshmallow creme", "marshmallow cream", "marshmallow fluff", "vegan marshmallow",
         "fish steak", "salmon steak", "tuna steak", "swordfish steak", "halibut steak",
         "turkey tenderloin", "chicken tenderloin", "hot dog relish", "hot dog bun", "gelatin-free", "gelatin free",
         "crab meat", "crabmeat", "lobster meat", "shrimp meat", "clam meat", "turkey sausage", "turkey italian sausage",
         "chicken sausage", "turkey bacon", "turkey ham", "turkey hot dog", "turkey pepperoni", "chicken hot dog"],
    ),
    "poultry": (
        ["chicken", "turkey", "duck", "goose", "cornish hen", "quail", "poultry"],
        ["meatless chicken", "vegetarian chicken", "chicken-flavored vegetable"],
    ),
    "fish": (
        ["fish", "salmon", "tuna", "cod", "haddock", "tilapia", "trout", "anchovy", "anchovies",
         "sardine", "mackerel", "halibut", "catfish", "snapper", "herring", "swordfish",
         "worcestershire"],
        ["goldfish", "swedish fish", "gummy fish", "gummy worms", "gummi fish"],
    ),
    "shellfish": (
        ["shrimp", "prawn", "crab", "lobster", "clam", "oyster", "mussel", "scallop", "crawfish",
         "crayfish", "squid", "calamari"],
        [],
    ),
    "dairy": (
        ["milk", "cheese", "cream", "butter", "yogurt", "yoghurt", "whey", "casein", "ghee",
         "buttermilk", "half-and-half", "half and half", "custard", "parmesan", "mozzarella",
         "cheddar", "ricotta", "feta", "mascarpone", "cool whip", "whipped topping", "margarine",
         "oleo", "oleomargarine", "pudding"],
        ["coconut milk", "almond milk", "soy milk", "rice milk", "oat milk", "cashew milk",
         "coconut cream", "cream of tartar", "butternut", "peanut butter", "almond butter",
         "cocoa butter", "apple butter", "nut butter", "sunflower butter", "seed butter",
         "cashew butter", "butterscotch", "buttercup", "non-dairy", "nondairy", "dairy-free",
         "vegan butter", "vegan cheese", "cream of coconut", "coconut butter", "soymilk",
         "milk chocolate", "vegan pudding", "dairy-free pudding"],
    ),
    "egg": (
        ["egg", "mayonnaise", "mayo", "meringue"],
        ["eggplant", "egg replacer", "eggless", "egg substitute", "egg-free"],
    ),
    "gluten": (
        ["flour", "bread", "breadcrumb", "pasta", "spaghetti", "macaroni", "noodle", "cracker",
         "cake mix", "biscuit", "bisquick", "wheat", "barley", "rye", "couscous", "tortilla",
         "pie crust", "pastry", "cereal", "oats", "oatmeal", "graham", "pita", "lasagna",
         "fettuccine", "linguine", "penne", "bun", "croissant", "soy sauce", "beer", "dough",
         "crust", "cookie", "wafer", "ladyfinger", "pretzel", "stuffing", "crouton", "panko",
         "cornbread", "brownie mix", "pancake mix", "muffin mix", "farina", "semolina", "bulgur",
         "seitan", "crescent roll", "cake", "pie shell", "pastry shell", "tart shell", "pie crust", "orzo", "ramen", "udon", "gnocchi", "breading", "matzo", "matzah", "rotini",
         "rotelle", "rigatoni", "ziti", "farfalle", "bowtie", "bow tie", "fusilli", "ravioli", "tortellini",
         "tortelloni", "manicotti", "cannelloni", "vermicelli", "angel hair", "capellini", "pappardelle",
         "tagliatelle", "lo mein", "chow mein", "dumpling wrapper", "wonton wrapper", "egg roll wrapper"],
        ["gluten-free", "gluten free", "cornflour", "corn flour", "rice flour", "almond flour",
         "coconut flour", "rice noodle", "corn tortilla", "cornstarch", "buckwheat flour",
         "tapioca flour", "chickpea flour", "potato flour", "root beer", "gluten-free crust",
         "cauliflower crust", "rice crust", "rice vermicelli", "glass noodle", "cellophane noodle",
         "shirataki", "soba-free", "rice cake", "corn cake", "popcorn cake", "cake yeast"],
    ),
    "nuts": (
        ["almond", "walnut", "pecan", "cashew", "pistachio", "hazelnut", "macadamia",
         "brazil nut", "pine nut", "peanut", "nuts", "praline", "marzipan", "nutella", "filbert",
         "chestnut"],
        ["butternut", "nutmeg", "coconut", "water chestnut", "nut-free", "doughnut", "donut"],
    ),
    "alcohol": (
        ["wine", "beer", "rum", "vodka", "whiskey", "whisky", "bourbon", "brandy", "liqueur",
         "sherry", "champagne", "tequila", "kahlua", "amaretto", "cognac"],
        ["wine vinegar", "rice vinegar", "root beer", "non-alcoholic", "alcohol-free",
         "ginger beer", "rum extract", "rum flavoring", "wine vinegar"],
    ),
}


_OIL_DRESSING = re.compile(r"italian|vinaigrette|oil (?:and|&) vinegar|balsamic|not salad dressing|fat.?free italian")
_ANALOGUE = re.compile(r"(?:vegetarian|veggie|meatless|soy|plant-based)\s+(?:dinner\s+)?(?:steak|burger|sausage|bacon|crumble|hot dog|dog|ground|chicken|patty|patties|nugget)")


def _compile(words: list[str]) -> re.Pattern:
    alts = "|".join(re.escape(w) + r"(?:s|es)?" for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![a-z])(?:{alts})(?![a-z])")


_PATTERNS = {
    tag: (_compile(pos), _compile(neg) if neg else None) for tag, (pos, neg) in _LEXICON.items()
}

TAGS = tuple(_LEXICON)


# Prepared products whose standard recipe contains other allergens even though the line does not say so.
_IMPLIED: list[tuple[re.Pattern, set[str]]] = [
    (re.compile(r"cream of (?:mushroom|chicken|celery)\s+soup|(?<![a-z])mushroom soup"), {"dairy", "gluten"}),
    (re.compile(r"almond bark|candy coating|white chocolate"), {"dairy"}),
    (re.compile(r"cake recipe"), {"egg", "dairy", "gluten"}),
    (re.compile(r"cookie dough"), {"dairy", "egg"}),
    (re.compile(r"crescent (?:roll|dough)"), {"dairy"}),
    (re.compile(r"(?:angel food|sponge|pound)\s+cake"), {"egg"}),
    (re.compile(r"pound\s+cake"), {"dairy"}),
    (re.compile(r"(?:pie|pastry|tart)\s+(?:shell|crust)"), {"dairy"}),
    (re.compile(r"(?:egg|wonton|lo mein|chow mein)\s+(?:noodle|roll|wrapper)"), {"egg"}),
    (re.compile(r"(?<![a-z])(?:brownie|cake|muffin|pancake|waffle|biscuit)\s+mix"), {"egg", "dairy"}),
]


def tag_line(line: str) -> set[str]:
    s = line.lower()
    if "pudding" in s or "pie filling" in s:  # Jell-O brand pudding / pie filling is not gelatin (only Jell-O gelatin dessert is)
        s = re.sub(r"jell-?o", " ", s)
    out: set[str] = set()
    for tag, (pos, neg) in _PATTERNS.items():
        if not pos.search(s):
            continue
        if neg is not None and not pos.search(neg.sub(" ", s)):
            continue  # only false-friend phrases matched
        out.add(tag)
    low = line.lower()
    for pat, extra in _IMPLIED:
        if pat.search(low):
            out |= extra
    # in vintage US recipes plain "salad dressing" means Miracle Whip-style (egg); oil-based ones are exempt
    if "miracle whip" in low or ("salad dressing" in low and not _OIL_DRESSING.search(low)):
        out.add("egg")
    return out


# Source ingredient lists are sometimes incomplete (e.g. "Hamburger-Vegetable Soup" lists no
# meat; "Damn Good Chili" only mentions hamburger in the steps). Protein words found in the
# TITLE or the INSTRUCTIONS therefore also count. These sources can only ever ADD a protein
# tag, so the effect is a stricter (safer) dietary filter, never a looser one. The cost is a
# small number of false exclusions (e.g. "garnish with bacon bits, optional"), which is the
# right trade-off when 90k+ safe alternatives exist.
_EXTRA_SOURCE_TAGS = {"meat", "poultry", "fish", "shellfish"}


def tag_recipe(ingredient_lines: list[str], title: str = "", steps: list[str] | None = None) -> set[str]:
    tags: set[str] = set()
    for line in ingredient_lines:
        tags |= tag_line(line)
    if title:
        tags |= tag_line(title) & (_EXTRA_SOURCE_TAGS | {"gluten"})
    if steps:
        step_text = " ".join(steps)
        if any(re.search(r"(?:vegetable|vegetarian|veggie)\s+(?:\w+\s+)?(?:bouillon|gelatin)", l.lower()) for l in ingredient_lines):
            step_text = re.sub(r"bouillon|gelatin", " ", step_text.lower())  # steps just reuse the vegetarian product named above
        step_tags = tag_line(step_text) & (_EXTRA_SOURCE_TAGS | {"gluten"})
        if any(_ANALOGUE.search(line.lower()) for line in ingredient_lines):
            step_tags -= {"meat", "poultry"}  # steps say "steaks"/"burger" but the product is a veggie analogue
        tags |= step_tags
    return tags


# constraint name -> recipe tags that VIOLATE it
CONSTRAINTS: dict[str, set[str]] = {
    "vegetarian": {"meat", "poultry", "fish", "shellfish"},
    "vegan": {"meat", "poultry", "fish", "shellfish", "dairy", "egg"},
    "pescatarian": {"meat", "poultry"},
    "dairy_free": {"dairy"},
    "egg_free": {"egg"},
    "gluten_free": {"gluten"},
    "nut_free": {"nuts"},
    "shellfish_free": {"shellfish"},
    "fish_free": {"fish"},
    "meat_free": {"meat", "poultry"},
    "alcohol_free": {"alcohol"},
}

# Words that map to a constraint name in free-text requests (used by the fallback parser)
CONSTRAINT_ALIASES: dict[str, str] = {
    "vegetarian": "vegetarian", "veggie": "vegetarian", "vegan": "vegan",
    "pescatarian": "pescatarian", "pescetarian": "pescatarian",
    "dairy-free": "dairy_free", "dairy free": "dairy_free", "no dairy": "dairy_free",
    "lactose-free": "dairy_free", "lactose free": "dairy_free",
    "egg-free": "egg_free", "egg free": "egg_free", "no eggs": "egg_free",
    "gluten-free": "gluten_free", "gluten free": "gluten_free", "no gluten": "gluten_free",
    "nut-free": "nut_free", "nut free": "nut_free", "no nuts": "nut_free",
    "peanut-free": "nut_free", "shellfish-free": "shellfish_free",
    "alcohol-free": "alcohol_free", "no alcohol": "alcohol_free", "halal": "alcohol_free",
}


def violated_tags(constraints: list[str]) -> set[str]:
    bad: set[str] = set()
    for c in constraints:
        bad |= CONSTRAINTS.get(c, set())
    return bad


def violates(recipe_tags: set[str], constraints: list[str]) -> bool:
    return bool(recipe_tags & violated_tags(constraints))
