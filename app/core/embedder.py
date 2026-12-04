"""Local embedding generation using sentence-transformers."""

import logging
from typing import Sequence

from sentence_transformers import SentenceTransformer

from app.config import get_settings

logger = logging.getLogger(__name__)


class LocalEmbedder:
    """Thread-safe lazy-loading wrapper for sentence-transformers/all-MiniLM-L6-v2."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().embedding_model
        self._model: SentenceTransformer | None = None

    def _ensure_loaded(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading local embedding model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def warmup(self) -> None:
        """Eagerly load the embedding model."""
        self._ensure_loaded()

    def embed_text(self, text: str) -> list[float]:
        """Generate a normalized 384-dim embedding vector for a single text."""
        model = self._ensure_loaded()
        vec = model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for multiple texts."""
        if not texts:
            return []
        model = self._ensure_loaded()
        vecs = model.encode(list(texts), normalize_embeddings=True)
        return [v.tolist() for v in vecs]

