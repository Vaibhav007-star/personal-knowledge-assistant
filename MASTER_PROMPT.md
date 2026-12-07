# MASTER PROMPT — Personal Knowledge Assistant

## 0. Identity
| Field | Value |
|---|---|
| Roadmap # | 40 |
| Level | Advanced |
| Priority | 4/5 (⭐⭐⭐⭐) |
| Repo name | `personal-knowledge-assistant` |
| One-line pitch | Local Vector-Indexed Personal Knowledge Assistant over 18,896 real SQuAD Wikipedia passages (`stanfordu/stanford-question-answering-dataset`) with live custom note ingestion (`POST /api/notes`), hybrid RAG retrieval, and a Three.js 3D Second-Brain Knowledge Graph. |

## 1. Dataset
- **Source**: Kaggle `stanfordu/stanford-question-answering-dataset` (`train-v1.1.json`, `dev-v1.1.json`)
- **Fetch**: `python scripts/fetch_data.py`
