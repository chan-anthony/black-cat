from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastembed import TextEmbedding

logger = logging.getLogger(__name__)


class Embedder:
    """Local CPU-only ONNX text embedder (keeps GPU/VRAM 100% dedicated to Ollama)."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            logger.info("Loading local CPU embedding model: %s", self.model_name)
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        return [vec.tolist() for vec in model.embed(texts)]

    async def warmup(self) -> int:
        """Load the embedding model and return its vector dimension."""
        vecs = await asyncio.to_thread(self._embed_sync, ["warmup"])
        return len(vecs[0])

    async def embed(self, text: str) -> list[float]:
        vecs = await asyncio.to_thread(self._embed_sync, [text])
        return vecs[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_sync, texts)
