"""A small, dependency-free vector index persisted to object storage.

Vectors are L2-normalised, so cosine similarity is a single matrix-vector product.
This comfortably serves tens of thousands of chunks inside one Lambda and costs
nothing when idle, unlike an always-on vector database.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass

import numpy as np

from app.storage import Storage


@dataclass
class SearchHit:
    score: float
    doc_id: str
    chunk_id: int
    text: str


class VectorIndex:
    def __init__(self, vectors: np.ndarray | None = None, meta: list[dict] | None = None):
        self.vectors = vectors if vectors is not None else np.zeros((0, 0), dtype=np.float32)
        self.meta: list[dict] = meta or []

    def __len__(self) -> int:
        return len(self.meta)

    # ---- mutation -------------------------------------------------------
    def upsert_document(self, doc_id: str, chunks: list[str], vectors: np.ndarray) -> None:
        """Replace every chunk of doc_id with the new chunks (idempotent re-ingest)."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.remove_document(doc_id)
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(self.meta) == 0:
            self.vectors = vectors
        else:
            if vectors.shape[1] != self.vectors.shape[1]:
                raise ValueError(
                    f"Embedding size changed ({self.vectors.shape[1]} -> {vectors.shape[1]}). "
                    "Rebuild the index after switching embedding models."
                )
            self.vectors = np.vstack([self.vectors, vectors])
        self.meta += [{"doc_id": doc_id, "chunk_id": i, "text": t} for i, t in enumerate(chunks)]

    def remove_document(self, doc_id: str) -> int:
        keep = [i for i, m in enumerate(self.meta) if m["doc_id"] != doc_id]
        removed = len(self.meta) - len(keep)
        if removed:
            self.meta = [self.meta[i] for i in keep]
            self.vectors = self.vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
        return removed

    # ---- query ----------------------------------------------------------
    def search(self, query_vector: np.ndarray, k: int = 4) -> list[SearchHit]:
        if len(self.meta) == 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        scores = self.vectors @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [
            SearchHit(float(scores[i]), self.meta[i]["doc_id"], self.meta[i]["chunk_id"], self.meta[i]["text"])
            for i in top
        ]

    def documents(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for m in self.meta:
            counts[m["doc_id"]] = counts.get(m["doc_id"], 0) + 1
        return counts

    # ---- persistence ----------------------------------------------------
    def save(self, storage: Storage, prefix: str) -> None:
        buf = io.BytesIO()
        np.save(buf, self.vectors, allow_pickle=False)
        # Write metadata first, vectors last: readers use the vectors file version as the cache key.
        storage.put(prefix + "meta.json", json.dumps(self.meta).encode())
        storage.put(prefix + "vectors.npy", buf.getvalue())

    @classmethod
    def load(cls, storage: Storage, prefix: str) -> "VectorIndex":
        raw_vectors = storage.get(prefix + "vectors.npy")
        raw_meta = storage.get(prefix + "meta.json")
        if raw_vectors is None or raw_meta is None:
            return cls()
        vectors = np.load(io.BytesIO(raw_vectors), allow_pickle=False)
        meta = json.loads(raw_meta)
        if len(meta) != len(vectors):  # caught mid-write; caller will retry on next request
            raise RuntimeError("Index files are out of sync")
        return cls(vectors, meta)


class CachedIndexLoader:
    """Keeps the index in memory across warm Lambda invocations; reloads when it changes."""

    def __init__(self, storage: Storage, prefix: str):
        self.storage = storage
        self.prefix = prefix
        self._version: str | None = None
        self._index = VectorIndex()

    def get(self) -> VectorIndex:
        version = self.storage.version(self.prefix + "vectors.npy")
        if version != self._version:
            self._index = VectorIndex.load(self.storage, self.prefix)
            self._version = version
        return self._index
