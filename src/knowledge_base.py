"""Vector-indexed Personal Knowledge Base over SQuAD + live user notes."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


def build_knowledge_base(project_root: Path) -> dict[str, Any]:
    raw_dir = project_root / "data" / "raw" / "squad"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    chunks = []
    dev_qa = []
    for fname, split in (("train-v1.1.json", "train"), ("dev-v1.1.json", "dev")):
        fpath = raw_dir / fname
        if not fpath.exists():
            continue
        raw = json.loads(fpath.read_text(encoding="utf-8"))
        for art in raw.get("data", []):
            title = str(art.get("title", "Note")).replace("_", " ")
            for para in art.get("paragraphs", []):
                ctx = str(para.get("context", "")).strip()
                if len(ctx) < 30:
                    continue
                cid = len(chunks)
                qas = para.get("qas", [])
                sample_q = str(qas[0]["question"]) if qas else ""
                chunks.append({"id": cid, "title": title, "text": ctx, "split": split, "source": "SQuAD", "sample_q": sample_q})
                if split == "dev" and qas and len(dev_qa) < 200:
                    dev_qa.append((cid, str(qas[0]["question"])))

    texts = [f"{c['title']}. {c['text']}" for c in chunks]
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2)
    tfidf = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=48, random_state=42)
    dense = normalize(svd.fit_transform(tfidf), norm="l2").astype(np.float32)

    coords_raw = dense[:, :3]
    scale = np.percentile(np.abs(coords_raw), 98, axis=0)
    scale[scale == 0] = 1.0
    xyz = np.clip(coords_raw / scale, -1.2, 1.2) * 2.8

    for idx, c in enumerate(chunks):
        c["xyz"] = [round(float(xyz[idx, 0]), 4), round(float(xyz[idx, 1]), 4), round(float(xyz[idx, 2]), 4)]

    # Evaluate Recall@5 on 200 real SQuAD dev questions
    hits_at_5 = 0
    for target_cid, q in dev_qa:
        q_v = vec.transform([q])
        q_d = normalize(svd.transform(q_v), norm="l2").astype(np.float32)
        sc = 0.65 * cosine_similarity(q_v, tfidf).ravel() + 0.35 * (dense @ q_d.T).ravel()
        top5 = np.argpartition(sc, -5)[-5:]
        if target_cid in top5:
            hits_at_5 += 1

    sparse.save_npz(proc_dir / "tfidf_matrix.npz", tfidf)
    np.save(proc_dir / "dense_svd.npy", dense)
    with (proc_dir / "kb_models.pkl").open("wb") as f:
        pickle.dump({"vectorizer": vec, "svd": svd, "coord_scale": scale}, f)
    (proc_dir / "chunks_store.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

    step = max(1, len(chunks) // 1800)
    manifold = [{"id": c["id"], "title": c["title"], "xyz": c["xyz"]} for c in chunks[::step][:1800]]
    (proc_dir / "manifold_sample.json").write_text(json.dumps(manifold, ensure_ascii=False), encoding="utf-8")

    metrics = {
        "total_passages": len(chunks),
        "vocab_size": len(vec.vocabulary_),
        "svd_dims": 48,
        "recall_at_5": round(hits_at_5 / max(len(dev_qa), 1), 4),
        "eval_questions": len(dev_qa),
    }
    (proc_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class KnowledgeVault:
    def __init__(self, proc_dir: Path) -> None:
        self.chunks: list[dict[str, Any]] = json.loads((proc_dir / "chunks_store.json").read_text(encoding="utf-8"))
        self.tfidf = sparse.load_npz(proc_dir / "tfidf_matrix.npz")
        self.dense = np.load(proc_dir / "dense_svd.npy")
        with (proc_dir / "kb_models.pkl").open("rb") as f:
            b = pickle.load(f)
        self.vec = b["vectorizer"]
        self.svd = b["svd"]
        self.coord_scale = b["coord_scale"]

    def add_note(self, title: str, text: str) -> dict[str, Any]:
        n_tfidf = self.vec.transform([f"{title}. {text}"])
        n_dense = normalize(self.svd.transform(n_tfidf), norm="l2").astype(np.float32)
        xyz = np.clip(n_dense[0, :3] / self.coord_scale, -1.2, 1.2) * 2.8

        self.tfidf = sparse.vstack([self.tfidf, n_tfidf])
        self.dense = np.vstack([self.dense, n_dense])
        note = {
            "id": len(self.chunks),
            "title": title.strip(),
            "text": text.strip(),
            "split": "user",
            "source": "Personal Note",
            "sample_q": "",
            "xyz": [round(float(v), 4) for v in xyz],
        }
        self.chunks.append(note)
        return note

    def query(self, question: str, top_k: int = 5) -> dict[str, Any]:
        q_v = self.vec.transform([question])
        q_d = normalize(self.svd.transform(q_v), norm="l2").astype(np.float32)
        sc = 0.65 * cosine_similarity(q_v, self.tfidf).ravel() + 0.35 * (self.dense @ q_d.T).ravel()
        top_idx = np.argpartition(sc, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(sc[top_idx])[::-1]]

        hits = [{**self.chunks[int(i)], "score": round(float(sc[int(i)]), 4)} for i in top_idx]
        q_toks = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
        best_sent = hits[0]["text"][:260] if hits else ""
        if hits:
            sents = re.split(r"(?<=[.!?])\s+", hits[0]["text"])
            best_sent = max(sents, key=lambda s: len(q_toks & set(re.findall(r"[a-z0-9]{3,}", s.lower()))))

        q_xyz = np.clip(q_d[0, :3] / self.coord_scale, -1.2, 1.2) * 2.8
        return {
            "query": question,
            "answer": best_sent,
            "query_xyz": [round(float(v), 4) for v in q_xyz],
            "hits": hits,
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(build_knowledge_base(root), indent=2))
