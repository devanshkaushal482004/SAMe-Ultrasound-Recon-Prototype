"""Faiss-backed dense retrieval index for Path B SAMe-DB.

Supports:
  - `fastembed` (`BAAI/bge-small-en-v1.5`, 384-D ONNX, runs cleanly on CPU without PyTorch)
  - `tfidf_svd` (pure scikit-learn dense fallback for offline/air-gapped use)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import faiss
import joblib
import numpy as np

from same_proto.csg.distill import load_units_jsonl
from same_proto.schemas import SemanticUnit


def _unit_to_index_text(u: SemanticUnit) -> str:
    """Text representation embedded into Faiss for symptom-to-anatomy retrieval.

    Indexes presenting symptom text `s` to maintain query-index symmetry when matching
    free-text complaints without diagnosis/organ leakage.
    """
    return f"symptoms: {u.s_symptom}"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


class SemanticFaissIndex:
    """Lightweight single-machine Faiss vector store over distilled SemanticUnits."""

    def __init__(
        self,
        index: faiss.Index,
        units: list[SemanticUnit],
        embedder_kind: str = "fastembed",
        model_name: str = "BAAI/bge-small-en-v1.5",
        tfidf_pipe: Any = None,
    ) -> None:
        self.index = index
        self.units = units
        self.embedder_kind = embedder_kind
        self.model_name = model_name
        self._tfidf_pipe = tfidf_pipe
        self._fastembed_model: Any = None

    def _ensure_embedder(self) -> None:
        if self.embedder_kind == "fastembed" and self._fastembed_model is None:
            from fastembed import TextEmbedding
            self._fastembed_model = TextEmbedding(model_name=self.model_name)

    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        if self.embedder_kind == "fastembed":
            self._ensure_embedder()
            vecs = list(self._fastembed_model.embed(texts, batch_size=batch_size))
            return _l2_normalize(np.vstack(vecs).astype(np.float32))
        if self.embedder_kind == "tfidf_svd":
            mat = self._tfidf_pipe.transform(texts)
            return _l2_normalize(np.asarray(mat, dtype=np.float32))
        raise ValueError(f"Unknown embedder_kind: {self.embedder_kind}")

    @classmethod
    def build(
        cls,
        units: list[SemanticUnit],
        embedder_kind: str = "fastembed",
        model_name: str = "BAAI/bge-small-en-v1.5",
        svd_dim: int = 192,
        batch_size: int = 128,
    ) -> "SemanticFaissIndex":
        if not units:
            raise ValueError("Cannot build Faiss index from empty unit list.")
        texts = [_unit_to_index_text(u) for u in units]

        if embedder_kind == "fastembed":
            from fastembed import TextEmbedding
            emb = TextEmbedding(model_name=model_name)
            vecs = _l2_normalize(np.vstack(list(emb.embed(texts, batch_size=batch_size))).astype(np.float32))
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            inst = cls(index=index, units=units, embedder_kind="fastembed", model_name=model_name)
            inst._fastembed_model = emb
            return inst

        if embedder_kind == "tfidf_svd":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import make_pipeline

            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True)
            n_comp = max(16, min(svd_dim, len(units) - 1, 256))
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            pipe = make_pipeline(vec, svd)
            vecs = _l2_normalize(pipe.fit_transform(texts).astype(np.float32))
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            return cls(
                index=index,
                units=units,
                embedder_kind="tfidf_svd",
                model_name=f"tfidf_svd_{n_comp}",
                tfidf_pipe=pipe,
            )

        raise ValueError(f"Unsupported embedder_kind: {embedder_kind}")

    def search(self, query: str, top_k: int = 15) -> list[tuple[SemanticUnit, float]]:
        q_vec = self.encode([query])
        k = min(top_k, len(self.units))
        scores, idxs = self.index.search(q_vec, k)
        results: list[tuple[SemanticUnit, float]] = []
        for s, i in zip(scores[0], idxs[0]):
            if i >= 0:
                results.append((self.units[int(i)], float(s)))
        return results

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "same_db.faiss"))
        meta = {
            "embedder_kind": self.embedder_kind,
            "model_name": self.model_name,
            "n_units": len(self.units),
            "dim": int(self.index.d),
        }
        (out_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self._tfidf_pipe is not None:
            joblib.dump(self._tfidf_pipe, out_dir / "tfidf_svd.joblib")
        with (out_dir / "units.jsonl").open("w", encoding="utf-8") as f:
            for u in self.units:
                f.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, out_dir: Path) -> "SemanticFaissIndex":
        meta = json.loads((out_dir / "index_meta.json").read_text(encoding="utf-8"))
        index = faiss.read_index(str(out_dir / "same_db.faiss"))
        units = load_units_jsonl(out_dir / "units.jsonl")
        tfidf_pipe = None
        if meta["embedder_kind"] == "tfidf_svd":
            tfidf_pipe = joblib.load(out_dir / "tfidf_svd.joblib")
        return cls(
            index=index,
            units=units,
            embedder_kind=meta["embedder_kind"],
            model_name=meta["model_name"],
            tfidf_pipe=tfidf_pipe,
        )
