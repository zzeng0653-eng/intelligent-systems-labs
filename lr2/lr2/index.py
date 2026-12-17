"""Плотный индекс SciFact: кодировщик sentence-transformers и поиск.

Корпус кодируется один раз; матрица и порядок doc_id сохраняются вместе с
паспортом индекса (модель, ревизия, размерность, предел длины, доля обрезанных
аннотаций, хеш матрицы).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

# префиксы и инструкции по карточкам моделей
def _cached_revision(model_name: str) -> str:
    """Коммит модели, который лежит в HF-кэше (refs/main); нужен для паспорта."""
    import os

    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    ref = cache / ("models--" + model_name.replace("/", "--")) / "refs" / "main"
    if ref.is_file():
        return ref.read_text(encoding="utf-8").strip()
    return "default"


MODELS: dict[str, dict[str, Any]] = {
    "BAAI/bge-small-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
    },
    "intfloat/e5-small-v2": {"query_prefix": "query: ", "passage_prefix": "passage: "},
    "sentence-transformers/all-MiniLM-L6-v2": {"query_prefix": "", "passage_prefix": ""},
}


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class DenseIndex:
    def __init__(self, embeddings: np.ndarray, doc_ids: list[str], meta: dict[str, Any]) -> None:
        self.embeddings = embeddings.astype(np.float32)
        self.doc_ids = doc_ids
        self.meta = meta

    # ------------------------------------------------------------------
    @classmethod
    def build(cls, corpus: dict[str, dict[str, Any]], model_name: str, *,
              batch_size: int = 64, revision: str | None = None) -> "DenseIndex":
        from sentence_transformers import SentenceTransformer

        from lr2.scifact import doc_text

        model = SentenceTransformer(model_name, revision=revision, device="cpu")
        prefix = MODELS.get(model_name, {}).get("passage_prefix", "")
        doc_ids = sorted(corpus)
        texts = [prefix + doc_text(corpus[doc_id]) for doc_id in doc_ids]
        embeddings = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=True)

        max_seq = int(getattr(model, "max_seq_length", 0) or 0)
        tokenizer = model.tokenizer
        truncated = 0
        for text in texts:
            n = len(tokenizer.encode(text, add_special_tokens=True))
            if max_seq and n > max_seq:
                truncated += 1

        meta = {
            "model": model_name,
            "revision": revision or _cached_revision(model_name),
            "dimension": int(embeddings.shape[1]),
            "max_seq_length": max_seq,
            "normalized": True,
            "query_prefix": MODELS.get(model_name, {}).get("query_prefix", ""),
            "passage_prefix": prefix,
            "documents": len(doc_ids),
            "truncated_share": truncated / len(doc_ids) if doc_ids else 0.0,
            "matrix_sha256": _sha256_array(embeddings),
        }
        return cls(embeddings, doc_ids, meta)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, embeddings=self.embeddings,
                            doc_ids=np.array(self.doc_ids, dtype=object))
        (path.with_suffix(".meta.json")).write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "DenseIndex":
        path = Path(path)
        data = np.load(path, allow_pickle=True)
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        return cls(data["embeddings"], [str(x) for x in data["doc_ids"]], meta)

    # ------------------------------------------------------------------
    def search(self, model_name: str, queries: list[str], top_k: int = 5) -> list[list[tuple[str, float]]]:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device="cpu")
        prefix = MODELS.get(model_name, {}).get("query_prefix", "")
        query_vectors = model.encode([prefix + q for q in queries], convert_to_numpy=True,
                                     normalize_embeddings=True)
        scores = query_vectors @ self.embeddings.T
        out = []
        for row in scores:
            order = np.argsort(-row)[:top_k]
            out.append([(self.doc_ids[i], float(row[i])) for i in order])
        return out


def save_run_index(index: DenseIndex, run_dir: Path, name: str = "index") -> dict[str, Any]:
    """Кладёт матрицу и паспорт в каталог запуска (артефакт)."""
    sha = index.save(run_dir / f"{name}.npz")
    meta = dict(index.meta)
    meta["archive_sha256"] = sha
    (run_dir / f"{name}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta
