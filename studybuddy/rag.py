"""Simple RAG pipeline: overlapping chunking, cached embeddings, cosine similarity.

Designed to be crystal clear and dependency-free beyond the Gemini embeddings API:
cosine similarity is implemented by hand with pure Python math.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from config import DEFAULT_CACHE_PATH, DEFAULT_EMBED_DIM, DEFAULT_EMBED_MODEL, NOTES_DIR
from llm_client import embed, embed_batch

EmbedSingleFn = Callable[[str], list[float]]
EmbedBatchFn = Callable[[Sequence[str]], list[list[float]]]


def hash_text(text: str) -> str:
    """Return a stable SHA-256 hash used as the embedding cache key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks of roughly ``size`` characters.

    Snaps chunk ends to a nearby whitespace boundary when possible so words
    aren't awkwardly cut in half, while preserving overlap between adjacent chunks.
    """
    if size <= 0:
        raise ValueError("Chunk size must be positive.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must satisfy 0 <= overlap < size.")

    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    total_len = len(normalized)

    while start < total_len:
        end = min(start + size, total_len)

        # Snap backward to nearest space when not at the end of the text
        if end < total_len:
            space_idx = normalized.rfind(" ", start + int(size * 0.6), end)
            if space_idx != -1:
                end = space_idx

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        next_start = max(start + 1, end - overlap)
        # Snap forward slightly to avoid starting mid-word if reasonable
        if next_start > 0 and normalized[next_start - 1] != " ":
            next_space = normalized.find(" ", next_start, min(end, next_start + 20))
            if next_space != -1:
                next_start = next_space + 1

        start = next_start

    return chunks


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors by hand."""
    if len(a) != len(b):
        raise ValueError(f"Vector lengths do not match: {len(a)} != {len(b)}")
    if not a:
        return 0.0

    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


class NotesIndex:
    """In-memory vector index backed by a SHA-256-keyed JSON embedding cache."""

    def __init__(
        self,
        cache_path: Path | str | None = DEFAULT_CACHE_PATH,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_dim: int = DEFAULT_EMBED_DIM,
    ) -> None:
        self.cache_path: Path | None = Path(cache_path) if cache_path else None
        self.embed_model: str = embed_model
        self.embed_dim: int = embed_dim
        self.chunks: list[dict[str, Any]] = []
        self._cache: dict[str, list[float]] = {}
        self._load_cache()

    def _cache_key(self, text: str) -> str:
        """Include model name and dimension so changing models invalidates cleanly."""
        return f"{self.embed_model}:{self.embed_dim}:{hash_text(text)}"

    def _load_cache(self) -> None:
        if not self.cache_path or not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._cache = {
                    k: [float(v) for v in vec]
                    for k, vec in raw.items()
                    if isinstance(vec, list)
                }
        except (OSError, json.JSONDecodeError, ValueError):
            self._cache = {}

    def save_cache(self) -> None:
        """Persist cached embeddings to disk as JSON."""
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

    @property
    def sources(self) -> list[str]:
        """Sorted list of unique source note filenames currently indexed."""
        return sorted({chunk["source"] for chunk in self.chunks})

    def _embed_missing(
        self,
        texts: Sequence[str],
        embed_batch_fn: EmbedBatchFn | None = None,
    ) -> tuple[list[list[float]], int, int]:
        """Look up cached vectors and call the embeddings API only for uncached chunks."""
        vectors: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        cache_hits = 0

        for idx, text in enumerate(texts):
            key = self._cache_key(text)
            cached = self._cache.get(key)
            if cached is not None:
                vectors[idx] = cached
                cache_hits += 1
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            fn = embed_batch_fn or (
                lambda batch: embed_batch(
                    batch,
                    model=self.embed_model,
                    output_dimensionality=self.embed_dim,
                )
            )
            new_vectors = fn(missing_texts)
            for idx, text, vec in zip(missing_indices, missing_texts, new_vectors):
                self._cache[self._cache_key(text)] = vec
                vectors[idx] = vec

        resolved: list[list[float]] = [v for v in vectors if v is not None]
        return resolved, cache_hits, len(missing_texts)

    def add_note(
        self,
        source_name: str,
        text: str,
        *,
        size: int = 500,
        overlap: int = 50,
        embed_batch_fn: EmbedBatchFn | None = None,
        persist_cache: bool = True,
    ) -> dict[str, int]:
        """Chunk, embed (with cache), and index one study note.

        Replaces existing chunks from the same ``source_name`` so re-uploading
        an updated file refreshes cleanly.
        """
        note_chunks = chunk_text(text, size=size, overlap=overlap)
        self.chunks = [c for c in self.chunks if c["source"] != source_name]
        if not note_chunks:
            return {"chunks": 0, "cache_hits": 0, "newly_embedded": 0}

        vectors, cache_hits, newly_embedded = self._embed_missing(
            note_chunks,
            embed_batch_fn=embed_batch_fn,
        )
        for idx, (chunk_str, vec) in enumerate(zip(note_chunks, vectors)):
            self.chunks.append(
                {
                    "id": hash_text(f"{source_name}:{idx}:{chunk_str}"),
                    "source": source_name,
                    "chunk_index": idx,
                    "text": chunk_str,
                    "embedding": vec,
                }
            )

        if persist_cache and newly_embedded > 0:
            self.save_cache()

        return {
            "chunks": len(note_chunks),
            "cache_hits": cache_hits,
            "newly_embedded": newly_embedded,
        }

    def build_from_directory(
        self,
        notes_dir: Path | str = NOTES_DIR,
        *,
        size: int = 500,
        overlap: int = 50,
        embed_batch_fn: EmbedBatchFn | None = None,
        persist_cache: bool = True,
    ) -> dict[str, Any]:
        """Load and index all ``.txt`` files inside ``notes_dir``."""
        directory = Path(notes_dir)
        self.chunks = []
        if not directory.exists():
            return {"files": 0, "total_chunks": 0, "cache_hits": 0, "newly_embedded": 0}

        txt_files = sorted(directory.glob("*.txt"))
        total_chunks = 0
        total_hits = 0
        total_new = 0

        for file_path in txt_files:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            stats = self.add_note(
                file_path.name,
                content,
                size=size,
                overlap=overlap,
                embed_batch_fn=embed_batch_fn,
                persist_cache=False,
            )
            total_chunks += stats["chunks"]
            total_hits += stats["cache_hits"]
            total_new += stats["newly_embedded"]

        if persist_cache and total_new > 0:
            self.save_cache()

        return {
            "files": len(txt_files),
            "total_chunks": total_chunks,
            "cache_hits": total_hits,
            "newly_embedded": total_new,
        }

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        *,
        min_score: float = 0.0,
        embed_fn: EmbedSingleFn | None = None,
    ) -> list[dict[str, Any]]:
        """Embed ``question`` and return the ``top_k`` most similar chunks."""
        if not self.chunks or not question.strip():
            return []

        fn = embed_fn or (
            lambda q: embed(
                q,
                model=self.embed_model,
                output_dimensionality=self.embed_dim,
            )
        )
        query_vector = fn(question.strip())

        scored: list[dict[str, Any]] = []
        for chunk in self.chunks:
            score = cosine_similarity(query_vector, chunk["embedding"])
            if score >= min_score:
                scored.append(
                    {
                        "source": chunk["source"],
                        "chunk_index": chunk["chunk_index"],
                        "text": chunk["text"],
                        "score": score,
                    }
                )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[: max(1, top_k)]


_default_index: NotesIndex | None = None


def get_default_index(notes_dir: Path | str = NOTES_DIR) -> NotesIndex:
    """Return a lazily initialized default index for quick module-level calls."""
    global _default_index
    if _default_index is None:
        _default_index = NotesIndex()
        _default_index.build_from_directory(notes_dir=notes_dir)
    return _default_index


def retrieve(question: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Convenience wrapper matching the Week 3 ``retrieve(question)`` signature."""
    return get_default_index().retrieve(question, top_k=top_k)
