"""Heuristic course labelling (starter / main / dessert / other) from recipe titles.

Lexical search cannot tell that "Macaroni And Cheese" is not a dessert, so retrieval takes a
course filter. Titles are short and very regular in this dataset, so simple rules work well;
a protein word in the title keeps "Chicken Pot Pie" out of the dessert bucket.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_DESSERT = (r"cake|cakes|pie|pies|cookie|cookies|brownie|brownies|pudding|ice cream|candy|fudge|"
            r"cobbler|cheesecake|tart|tarts|mousse|frosting|icing|truffles?|parfait|custard|crisp|"
            r"crumble|sorbet|sundae|bars|cupcakes?|donuts?|doughnuts?|pralines?|toffee|dessert|"
            r"shortbread|macaroons?|meringues?|gingerbread|flan|baklava|tiramisu|trifle|"
            r"jello|gelatin|churros?")
_STARTER = (r"soup|soups|salad|salads|dip|dips|appetizers?|bisque|chowder|broth|bruschetta|"
            r"gazpacho|slaw|starter|canapes?|antipasto|guacamole|hummus|salsa")
_OTHER = (r"sauce|sauces|dressing|jam|jelly|preserves|punch|drink|beverage|cocktail|marinade|"
          r"seasoning|syrup|relish|pickles?|glaze|gravy|rub|spread|smoothie|shake|tea|"
          r"coffee|lemonade|bread|rolls?|muffins?|biscuits?|pancakes?|waffles?|breakfast|"
          r"granola|cereal|mix|wine|hotcakes|hot cakes|liqueur|eggnog|cider")
_MEAT_TITLE = (r"chicken|beef|pork|ham|bacon|turkey|sausage|lamb|veal|tuna|shrimp|salmon|fish|"
               r"crab|lobster|meatball|meatloaf|steak|ribs|roast|hamburger|burger")

COURSES = ("starter", "main", "dessert")


def label_titles(titles: pd.Series) -> np.ndarray:
    t = titles.str.lower()
    is_meat = t.str.contains(rf"\b(?:{_MEAT_TITLE})\b", regex=True)
    dessert = t.str.contains(rf"\b(?:{_DESSERT})\b", regex=True) & ~is_meat
    saucy = t.str.contains(r"\b(?:dressing|sauce|sauces|marinade|gravy)\b", regex=True)
    starter = t.str.contains(rf"\b(?:{_STARTER})\b", regex=True) & ~dessert & ~saucy
    other = t.str.contains(rf"\b(?:{_OTHER})\b", regex=True) & ~dessert & ~starter & ~is_meat
    out = np.full(len(t), "main", dtype=object)
    out[other.to_numpy()] = "other"
    out[starter.to_numpy()] = "starter"
    out[dessert.to_numpy()] = "dessert"
    return out
