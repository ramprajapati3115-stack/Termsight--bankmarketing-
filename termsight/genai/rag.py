"""Retrieval-Augmented Generation: a tiny local retriever over knowledge/*.md.

Default backend: TF-IDF cosine similarity (free, offline, deterministic).
Optional backend: Hugging Face sentence-transformers embeddings
(set RAG_BACKEND=hf and install requirements-genai.txt).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"
HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class Chunk:
    source: str
    heading: str
    text: str


def load_chunks(directory: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    """Chunking strategy: one chunk per '## ' section, so each chunk is one self-contained rule."""
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        for block in re.split(r"\n(?=## )", path.read_text(encoding="utf-8")):
            block = block.strip()
            if not block.startswith("## "):
                continue
            heading, _, body = block.partition("\n")
            chunks.append(Chunk(path.name, heading.lstrip("# ").strip(), body.strip()))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk] | None = None, backend: str | None = None):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.backend = (backend or os.getenv("RAG_BACKEND", "tfidf")).lower()
        docs = [f"{c.heading}. {c.text}" for c in self.chunks]
        if self.backend == "hf":
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(HF_MODEL)
            self._matrix = self._encoder.encode(docs, normalize_embeddings=True)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            self._matrix = self._vectorizer.fit_transform(docs)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        if self.backend == "hf":
            q = self._encoder.encode([query], normalize_embeddings=True)
            scores = (self._matrix @ q.T).ravel()
        else:
            scores = (self._matrix @ self._vectorizer.transform([query]).T).toarray().ravel()
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


def format_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(
        f'<doc id="{i + 1}" source="{c.source}" section="{c.heading}">\n{c.text}\n</doc>'
        for i, (c, _) in enumerate(hits))
