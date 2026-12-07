# Personal Knowledge Assistant

> Roadmap #40 (Advanced, Priority 4/5) — Vector-Indexed Personal Knowledge Assistant over **real SQuAD passages** (`stanfordu/stanford-question-answering-dataset`) + live custom note ingestion, hybrid RAG retrieval, and a **Three.js 3D Second-Brain Knowledge Graph**.

## Quickstart
```bash
pip install -r requirements.txt
python scripts/fetch_data.py
python -m src.knowledge_base
uvicorn app:app --host 127.0.0.1 --port 8015
```

## Run Tests
```bash
python -m pytest -v
```
