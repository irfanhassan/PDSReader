"""
RAG service backed by Qdrant vector database.

Splits text into overlapping chunks, embeds them with OpenAI, stores them
in Qdrant, and retrieves the most relevant chunks by cosine similarity.
Falls back to an in-memory numpy store if Qdrant is not available.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np
from openai import OpenAI

import config


@dataclass
class RetrievalResult:
    text: str
    score: float
    index: int


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_document(text: str) -> list[str]:
    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + config.CHUNK_SIZE, length)

        if end < length:
            search_from = max(start + config.CHUNK_SIZE // 2, 0)
            search_len  = end - search_from

            para_break = text.rfind("\n\n", search_from, end)
            if para_break > search_from:
                end = para_break + 2
            else:
                line_break = text.rfind("\n", max(end - 200, search_from), end)
                if line_break > search_from:
                    end = line_break + 1

        chunk = text[start:end].strip()
        if len(chunk) > 50:
            chunks.append(chunk)

        start = max(start + 1, end - config.CHUNK_OVERLAP)

    return chunks


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda e: e.index)]


def _embed_single(client: OpenAI, text: str) -> list[float]:
    return _embed_batch(client, [text])[0]


# ---------------------------------------------------------------------------
# In-memory numpy fallback store
# ---------------------------------------------------------------------------

class _NumpyStore:
    def __init__(self) -> None:
        self._texts:      list[str]   = []
        self._embeddings: np.ndarray | None = None

    def reset(self) -> None:
        self._texts = []
        self._embeddings = None

    def add(self, texts: list[str], embeddings: list[list[float]]) -> None:
        self._texts.extend(texts)
        mat = np.array(embeddings, dtype=np.float32)
        self._embeddings = mat if self._embeddings is None else np.vstack([self._embeddings, mat])

    def search(self, query_vec: list[float], top_k: int) -> list[RetrievalResult]:
        if self._embeddings is None or len(self._texts) == 0:
            return []

        q = np.array(query_vec, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-10

        mat = self._embeddings.copy()
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat /= norms + 1e-10

        scores = mat @ q
        top_indices = np.argsort(scores)[::-1][:top_k]

        return sorted(
            [RetrievalResult(text=self._texts[i], score=float(scores[i]), index=i)
             for i in top_indices],
            key=lambda r: r.index,
        )

    @property
    def chunk_count(self) -> int:
        return len(self._texts)


# ---------------------------------------------------------------------------
# Qdrant store
# ---------------------------------------------------------------------------

def _try_import_qdrant():
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams, PointStruct
        return QdrantClient, Distance, VectorParams, PointStruct
    except ImportError:
        return None


class _QdrantStore:
    def __init__(self, host: str, port: int) -> None:
        imports = _try_import_qdrant()
        if imports is None:
            raise RuntimeError("qdrant-client not installed")
        QdrantClient, self._Distance, self._VectorParams, self._PointStruct = imports
        self._client = QdrantClient(host=host, port=port)
        self._next_id = 0
        self._chunk_count = 0

    def reset(self) -> None:
        collections = [c.name for c in self._client.get_collections().collections]
        if config.COLLECTION_NAME in collections:
            self._client.delete_collection(config.COLLECTION_NAME)
        self._client.create_collection(
            collection_name=config.COLLECTION_NAME,
            vectors_config=self._VectorParams(
                size=config.VECTOR_SIZE,
                distance=self._Distance.COSINE,
            ),
        )
        self._next_id = 0
        self._chunk_count = 0

    def add(self, texts: list[str], embeddings: list[list[float]]) -> None:
        points = [
            self._PointStruct(
                id=self._next_id + i,
                vector=emb,
                payload={"text": text, "index": self._next_id + i},
            )
            for i, (text, emb) in enumerate(zip(texts, embeddings))
        ]
        self._client.upsert(collection_name=config.COLLECTION_NAME, points=points)
        self._next_id += len(texts)
        self._chunk_count += len(texts)

    def search(self, query_vec: list[float], top_k: int) -> list[RetrievalResult]:
        hits = self._client.search(
            collection_name=config.COLLECTION_NAME,
            query_vector=query_vec,
            limit=top_k,
            with_payload=True,
        )
        return sorted(
            [RetrievalResult(
                text=h.payload["text"],
                score=h.score,
                index=h.payload["index"],
            ) for h in hits],
            key=lambda r: r.index,
        )

    @property
    def chunk_count(self) -> int:
        return self._chunk_count


# ---------------------------------------------------------------------------
# Public RagService
# ---------------------------------------------------------------------------

class RagService:
    def __init__(self, api_key: str) -> None:
        self._openai = OpenAI(api_key=api_key)
        self._store  = self._make_store()

    def _make_store(self):
        try:
            store = _QdrantStore(config.QDRANT_HOST, config.QDRANT_PORT)
            store.reset()
            return store
        except Exception:
            print(
                "[INFO] Qdrant not available — using in-memory numpy store.",
                file=sys.stderr,
            )
            return _NumpyStore()

    @property
    def chunk_count(self) -> int:
        return self._store.chunk_count

    def build_index(
        self,
        document_text: str,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        self._store.reset()
        chunks = _chunk_document(document_text)
        total  = len(chunks)
        done   = 0

        for batch_start in range(0, total, config.EMBEDDING_BATCH):
            batch = chunks[batch_start : batch_start + config.EMBEDDING_BATCH]
            embeddings = _embed_batch(self._openai, batch)
            self._store.add(batch, embeddings)
            done += len(batch)
            if on_progress:
                on_progress(done, total)

    def retrieve(self, query: str, top_k: int = config.TOP_K) -> list[RetrievalResult]:
        query_vec = _embed_single(self._openai, query)
        return self._store.search(query_vec, top_k)
