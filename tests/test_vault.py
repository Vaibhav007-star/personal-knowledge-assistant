"""Tests for Personal Knowledge Assistant."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import app


def test_health() -> None:
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200


def test_vault_when_built() -> None:
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (proc_dir / "tfidf_matrix.npz").exists():
        return
    client = TestClient(app)
    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert m.json()["recall_at_5"] > 0.50

    note = client.post("/api/notes", json={"title": "Rocket Lab Note", "text": "Electron launch vehicle uses Rutherford electric pump-fed engines."})
    assert note.status_code == 200

    ask = client.post("/api/ask", json={"question": "Which rocket uses Rutherford electric engines?", "top_k": 3})
    assert ask.status_code == 200
    assert any(h["source"] == "Personal Note" for h in ask.json()["hits"])
