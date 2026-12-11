"""Summary embeddings for semantic retrieval.

Default (per the brief): sentence-transformers `all-MiniLM-L6-v2` (384 dims), run locally.
Pin the model name and, if you want byte-identical runs, the revision via
FRAUDSCOPE_EMBED_REVISION.

`HashingEmbedder` is a deterministic, dependency-free 384-dim bag-of-words embedder used in
unit tests and offline CI. It is weaker than MiniLM; every stored row records which
embedder produced it, and retrieval refuses to compare vectors from different embedders.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

EMBED_DIM = 384
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    name: str
    dim: int
    # cosine similarity that unrelated case summaries already reach (templated text shares
    # many tokens). Scores are rescaled as (cos - floor) / (1 - floor). Tune on validation.
    similarity_floor: float

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic token-hashing embedder (tests / offline)."""

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim
        self.name = f"hashing-v1-{dim}"
        self.similarity_floor = 0.2

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = re.findall(r"[a-z_]+|\d+", text.lower())
            grams = tokens + [a + " " + b for a, b in zip(tokens, tokens[1:])]
            for tok in grams:
                h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:8], "big")
                out[i, h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = MINILM, revision: str | None = None, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        revision = revision or os.environ.get("FRAUDSCOPE_EMBED_REVISION")
        self.model = SentenceTransformer(model_name, revision=revision, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.name = f"{model_name}@{revision or 'default'}"
        self.similarity_floor = 0.6  # measured: unrelated FraudScope summaries score ~0.5-0.7

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(kind: str | None = None) -> Embedder:
    """`kind` = 'minilm' (default) or 'hashing'. Env: FRAUDSCOPE_EMBEDDER."""
    kind = (kind or os.environ.get("FRAUDSCOPE_EMBEDDER") or "minilm").lower()
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "minilm":
        return SentenceTransformerEmbedder()
    raise ValueError(f"Unknown embedder '{kind}'")
