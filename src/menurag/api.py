"""FastAPI app.  Run:  uvicorn menurag.api:app --app-dir src --port 8000

Works with no API key (rule-based planner, no chef notes). If LLM_API_KEY / GROQ_API_KEY is set,
the LLM refines the plan and writes the notes; dish selection and diet filtering stay rule-based.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .llm import LLM, LLMError
from .menu import build_menu
from .retrieval import Retriever

ROOT = Path(__file__).resolve().parents[2]
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["retriever"] = Retriever(os.environ.get("RECIPES_PARQUET", ROOT / "data" / "recipes.parquet"))
    try:
        STATE["llm"] = LLM()
    except LLMError:
        STATE["llm"] = None
    yield


app = FastAPI(title="menu-rag", lifespan=lifespan)


class MenuRequest(BaseModel):
    request: str = Field(min_length=3, max_length=500)
    use_llm: bool = True


@app.get("/health")
def health():
    return {"ok": True, "recipes": STATE["retriever"].n, "llm_enabled": STATE["llm"] is not None}


@app.post("/menu")
def menu(req: MenuRequest):
    llm = STATE["llm"] if req.use_llm else None
    try:
        return build_menu(req.request, STATE["retriever"], llm).to_dict()
    except Exception as e:  # never leak a stack trace to the client
        raise HTTPException(status_code=500, detail="menu generation failed") from e


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
