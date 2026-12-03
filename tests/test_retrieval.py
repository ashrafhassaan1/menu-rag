import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from menurag.retrieval import Retriever, analyze

PARQUET = ROOT / "data" / "recipes.parquet"
pytestmark = pytest.mark.skipif(not PARQUET.exists(), reason="run scripts/ingest.py first")

@pytest.fixture(scope="module")
def R():
    return Retriever(PARQUET)

def test_stemming():
    assert analyze("Tomatoes and noodles") == ["tomato", "noodle"]

def test_hard_filter_never_returns_violations(R):
    for q in ["vegetable soup", "chocolate dessert", "pasta main", "chicken curry"]:
        for hit in R.search(q, k=10, exclude_constraints=["vegetarian", "dairy_free"]):
            assert not ({"meat", "poultry", "fish", "shellfish", "dairy"} & set(hit.tags)), (q, hit.title)

def test_titles_are_diverse(R):
    titles = [h.title.lower() for h in R.search("vegetable soup", k=5)]
    assert len(set(titles)) == len(titles)

def test_exclude_terms(R):
    for hit in R.search("beef stew", k=10, exclude_terms=["mushroom"]):
        assert not any("mushroom" in i.lower() for i in hit.ingredients)

def test_latency_is_interactive(R):
    import time
    R.search("warmup")
    t = time.perf_counter(); R.search("italian pasta tomato basil", k=5)
    assert (time.perf_counter() - t) < 0.25
