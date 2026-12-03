import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "recipes.parquet").exists(), reason="run scripts/ingest.py")

def test_api_menu(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False); monkeypatch.delenv("GROQ_API_KEY", raising=False)
    from fastapi.testclient import TestClient
    from menurag.api import app
    with TestClient(app) as c:
        assert c.get("/health").json()["ok"]
        r = c.post("/menu", json={"request": "vegan dinner"})
        assert r.status_code == 200 and r.json()["violations"] == []
        assert c.post("/menu", json={"request": "x"}).status_code == 422
        assert c.get("/").status_code == 200
