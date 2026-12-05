
"""Local embedding generation using sentence-transformers."""

import logging
import math
from threading import Lock
from typing import Sequence

from sentence_transformers import SentenceTransformer

from app.config import get_settings

logger = logging.getLogger(__name__)

# The Supabase memory_versions and observations tables use vector(384).
EXPECTED_EMBEDDING_DIMENSION = 384


class LocalEmbedder:
    """
    Thread-safe lazy-loading wrapper for sentence-transformers.

    Default model: sentence-transformers/all-MiniLM-L6-v2
    Expected embedding dimension: 384
    """

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().embedding_model
        self._model: SentenceTransformer | None = None
        self._model_lock = Lock()

    def _ensure_loaded(self) -> SentenceTransformer:
        """Load the model exactly once, even under concurrent requests."""
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    logger.info(
                        "Loading local embedding model: %s",
                        self._model_name,
                    )
                    model = SentenceTransformer(self._model_name)

                    dimension = model.get_embedding_dimension()
                    if dimension != EXPECTED_EMBEDDING_DIMENSION:
                        raise ValueError(
                            f"Embedding model '{self._model_name}' produces "
                            f"{dimension}-dimensional vectors, but MemoryMesh "
                            f"requires {EXPECTED_EMBEDDING_DIMENSION} dimensions."
                        )

                    self._model = model

        return self._model

    @staticmethod
    def _validate_text(text: str) -> None:
        """Reject invalid or empty embedding input."""
        if not isinstance(text, str):
            raise TypeError("Embedding input must be a string.")

        if not text.strip():
            raise ValueError("Cannot generate an embedding from empty text.")

    @staticmethod
    def _validate_vector(vector: Sequence[float]) -> list[float]:
        """Convert an embedding to Python floats and validate its contents."""
        result = [float(value) for value in vector]

        if len(result) != EXPECTED_EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected a {EXPECTED_EMBEDDING_DIMENSION}-dimensional "
                f"embedding, received {len(result)} dimensions."
            )

        if not all(math.isfinite(value) for value in result):
            raise ValueError("Embedding contains non-finite values.")

        return result

    def warmup(self) -> None:
        """Eagerly load the embedding model."""
        self._ensure_loaded()

    def embed_text(self, text: str) -> list[float]:
        """Generate a normalized 384-dimensional embedding."""
        self._validate_text(text)

        model = self._ensure_loaded()

        vector = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return self._validate_vector(vector)

    def embed_batch(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Generate normalized 384-dimensional embeddings for multiple texts."""
        if not texts:
            return []

        for text in texts:
            self._validate_text(text)

        model = self._ensure_loaded()

        vectors = model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        if len(vectors) != len(texts):
            raise RuntimeError(
                "Embedding model returned an unexpected number of vectors."
            )

        return [
            self._validate_vector(vector)
            for vector in vectors
        ]
