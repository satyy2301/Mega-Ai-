"""
FAISS-backed RAG index built from the pre-seeded knowledge base.
Singleton: built once at startup, reused across all requests.
"""
from __future__ import annotations

import logging
import numpy as np

from app.knowledge.documents import DOCUMENTS

logger = logging.getLogger(__name__)


class RAGIndex:
    _instance: "RAGIndex | None" = None

    def __new__(cls) -> "RAGIndex":
        if cls._instance is None:
            inst = super().__new__(cls)
            inst._built = False
            cls._instance = inst
        return cls._instance

    def build(self) -> None:
        if self._built:
            return
        logger.info("Building FAISS RAG index from %d documents …", len(DOCUMENTS))
        from sentence_transformers import SentenceTransformer
        import faiss

        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        self._docs = DOCUMENTS
        texts = [f"{d['title']}\n{d['content']}" for d in self._docs]
        embeddings = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        embeddings = embeddings.astype("float32")

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)  # inner-product (cosine similarity after normalisation)
        self._index.add(embeddings)
        self._built = True
        logger.info("FAISS index ready — %d vectors, dim=%d", self._index.ntotal, dim)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Return top-k docs with relevance scores."""
        if not self._built:
            self.build()

        q_emb = self._model.encode([query], normalize_embeddings=True).astype("float32")
        distances, indices = self._index.search(q_emb, k)

        results = []
        for score, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            doc = self._docs[idx]
            results.append({
                "chunk_id": doc["id"],
                "title": doc["title"],
                "content": doc["content"],
                "source": doc["source"],
                "category": doc["category"],
                "relevance_score": float(score),
            })
        return results


# Singleton
rag_index = RAGIndex()
