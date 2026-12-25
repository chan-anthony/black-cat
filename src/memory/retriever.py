from __future__ import annotations

import math
import time

from .db import MemoryDB, MemoryRecord, MessageRecord
from .embedder import Embedder


class MemoryRetriever:
    """Retrieves long-term episodic memories using sqlite-vec + recency/importance re-ranking."""

    def __init__(self, db: MemoryDB, embedder: Embedder) -> None:
        self.db = db
        self.embedder = embedder

    async def recall(
        self,
        recent_messages: list[MessageRecord],
        *,
        limit: int = 5,
        min_similarity: float = 0.25,
    ) -> list[MemoryRecord]:
        if not recent_messages:
            return []

        # Build query from the last few messages so recall reflects the current topic
        query_lines = [f"{m.author_name}: {m.content}" for m in recent_messages[-4:]]
        query_text = "\n".join(query_lines).strip()
        return await self.recall_by_query(
            query_text, limit=limit, min_similarity=min_similarity
        )

    async def recall_by_query(
        self,
        query_text: str,
        *,
        limit: int = 5,
        min_similarity: float = 0.25,
    ) -> list[MemoryRecord]:
        query_text = query_text.strip()
        if not query_text or not self.db.has_memories:
            return []

        query_vec = await self.embedder.embed(query_text)
        candidates = self.db.search_memories(query_vec, limit=max(20, limit * 4))
        if not candidates:
            return []

        now = time.time()
        scored: list[MemoryRecord] = []
        for mem in candidates:
            # Cosine distance in sqlite-vec is in [0, 2]; convert to similarity in [0, 1]
            similarity = max(0.0, 1.0 - mem.distance)
            if similarity < min_similarity:
                continue

            age_hours = max(0.0, (now - mem.last_accessed) / 3600.0)
            # ~1-week exponential recency decay
            recency = math.exp(-age_hours / 168.0)
            importance = max(1, min(10, mem.importance)) / 10.0

            mem.score = (0.60 * similarity) + (0.20 * recency) + (0.20 * importance)
            scored.append(mem)

        scored.sort(key=lambda m: m.score, reverse=True)
        top = scored[:limit]
        if top:
            self.db.touch_memories(m.id for m in top)
        return top
