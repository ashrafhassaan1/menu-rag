import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from menurag.llm import LLM, LLMError

def test_from_spec_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    l = LLM.from_spec("gemini:some-model")
    assert l.model == "some-model" and "generativelanguage" in l.base_url and l.api_key == "k"

def test_from_spec_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    l = LLM.from_spec("groq:llama-3.3-70b-versatile")
    assert "groq" in l.base_url and l.api_key == "g"

def test_from_spec_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError):
        LLM.from_spec("gemini:x")

def test_bare_model_uses_default(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g"); monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert LLM.from_spec("llama-3.3-70b-versatile").model == "llama-3.3-70b-versatile"
