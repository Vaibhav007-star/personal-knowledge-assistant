"""FastAPI backend for Personal Knowledge Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.knowledge_base import KnowledgeVault

PROJECT_ROOT = Path(__file__).resolve().parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(title="Personal Knowledge Assistant", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_VAULT: KnowledgeVault | None = None


def get_vault() -> KnowledgeVault:
    global _VAULT
    if _VAULT is None:
        if not (PROC_DIR / "tfidf_matrix.npz").exists():
            raise HTTPException(status_code=503, detail="Knowledge vault not built yet.")
        _VAULT = KnowledgeVault(PROC_DIR)
    return _VAULT


class QueryReq(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(5, ge=1, le=15)


class NoteReq(BaseModel):
    title: str = Field(..., min_length=2, max_length=120)
    text: str = Field(..., min_length=10, max_length=5000)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((TEMPLATES_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/metrics")
def metrics() -> Any:
    return json.loads((PROC_DIR / "metrics.json").read_text(encoding="utf-8"))


@app.get("/api/manifold")
def manifold() -> Any:
    return json.loads((PROC_DIR / "manifold_sample.json").read_text(encoding="utf-8"))


@app.post("/api/ask")
def ask(req: QueryReq) -> dict[str, Any]:
    return get_vault().query(req.question, top_k=req.top_k)


@app.post("/api/notes")
def add_note(req: NoteReq) -> dict[str, Any]:
    return get_vault().add_note(req.title, req.text)
