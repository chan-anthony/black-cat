from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class OllamaClient:
    """Async client for a remote Ollama server, serialized for a single large model."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        num_ctx: int = 16384,
        think: bool | str | None = None,
        timeout: float = 120.0,
        api_key: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.think = think
        self._lock = asyncio.Lock()

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"

        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=15.0),
        )

    async def close(self) -> None:
        await self._client.aclose()

    def _model_matches(self, candidate: str) -> bool:
        target = self.model.strip()
        name = candidate.strip()
        if not target or not name:
            return False
        if name == target:
            return True
        if ":" not in target and name == f"{target}:latest":
            return True
        if ":" not in name and target == f"{name}:latest":
            return True
        return False

    async def is_model_loaded(self) -> bool:
        """Return True if the configured model is currently loaded/mounted in Ollama (/api/ps)."""
        try:
            resp = await self._client.get("/api/ps", timeout=5.0)
            resp.raise_for_status()
            models = resp.json().get("models") or []
            for m in models:
                if not isinstance(m, dict):
                    continue
                if self._model_matches(str(m.get("name") or "")) or self._model_matches(str(m.get("model") or "")):
                    return True
            return False
        except Exception as exc:
            logger.debug("Could not check Ollama /api/ps at %s: %s", self.base_url, exc)
            return False

    async def health_check(self) -> bool:
        """Verify the remote Ollama server is reachable and check if the model is listed."""
        try:
            resp = await self._client.get("/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if any(self._model_matches(m) for m in models):
                logger.info("Connected to Ollama at %s (model '%s' available)", self.base_url, self.model)
            else:
                logger.warning(
                    "Connected to Ollama at %s, but model '%s' was not found in /api/tags (available: %s)",
                    self.base_url,
                    self.model,
                    ", ".join(models[:10]) or "none",
                )
            return True
        except Exception as exc:
            logger.error("Failed to reach Ollama at %s: %s", self.base_url, exc)
            return False

    async def _post_chat(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float,
        schema: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        label: str = "chat",
    ) -> dict[str, Any] | None:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": messages,
            "options": {"num_ctx": self.num_ctx, "temperature": temperature},
        }
        if schema is not None:
            payload["format"] = schema
        if tools is not None:
            payload["tools"] = tools
        if self.think is not None:
            payload["think"] = self.think

        async with self._lock:
            try:
                resp = await self._client.post("/api/chat", json=payload)
                resp.raise_for_status()
                msg = resp.json().get("message")
                return msg if isinstance(msg, dict) else None
            except httpx.HTTPStatusError as exc:
                logger.error("Ollama HTTP %d error (%s): %s", exc.response.status_code, label, exc.response.text[:500])
                return None
            except httpx.HTTPError as exc:
                logger.error("Ollama HTTP error (%s): %s", label, exc)
                return None
            except Exception:
                logger.exception("Unexpected Ollama error (%s)", label)
                return None

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        temperature: float = 0.7,
        images: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Send a single-turn chat request enforcing a JSON schema."""
        user_msg: dict[str, Any] = {"role": "user", "content": user}
        if images:
            user_msg["images"] = images

        msg = await self._post_chat(
            messages=[{"role": "system", "content": system}, user_msg],
            temperature=temperature,
            schema=schema,
            label="json",
        )
        if not msg:
            return None
        return self._parse_json(str(msg.get("content") or ""))

    async def chat_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.8,
    ) -> dict[str, Any] | None:
        """Send a multi-turn chat request with native Ollama tool definitions."""
        return await self._post_chat(
            messages=messages,
            temperature=temperature,
            tools=tools,
            label="tools",
        )

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any] | None:
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                logger.warning("Could not parse JSON from model output: %s", text[:300])
                return None
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                logger.warning("Malformed JSON in model output: %s", text[:300])
                return None
