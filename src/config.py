from __future__ import annotations

from datetime import timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class BehaviorConfig(BaseModel):
    debounce_seconds: float = 1.5
    channel_cooldown_seconds: float = 25.0
    working_memory_messages: int = 15
    recalled_memories_limit: int = 5
    idle_consolidation_minutes: float = 4.0
    min_messages_to_consolidate: int = 6
    self_reflection_interval_messages: int = 30
    max_self_state_words: int = 220
    typing_cps: float = 18.0
    typing_min_seconds: float = 0.3
    typing_max_seconds: float = 1.2
    max_tool_steps: int = 6
    followup_poll_seconds: float = 15.0
    status_poll_seconds: float = 60.0
    max_images_per_turn: int = 3
    max_image_dimension: int = 1024
    max_image_bytes: int = 10_485_760


class CoreConfig(BaseModel):
    behavior: BehaviorConfig = Field(default_factory=BehaviorConfig)
    core_prompt: str


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    discord_token: str = ""
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "muse-glimmer-1.5:30b"
    ollama_num_ctx: int = 16384
    ollama_think: str = "medium"
    ollama_timeout: float = 120.0
    ollama_api_key: str = ""

    bot_name: str = "Black Cat"
    allowed_channel_ids: str = ""
    allow_all_channels: bool = False
    allowed_dm_user_ids: str = ""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    data_dir: Path = Path("data")
    fastembed_cache_path: Path = Path("cache/fastembed")
    config_path: Path = Path("config/core.yaml")
    log_level: str = "INFO"
    decision_debug: bool = False
    debug_fallback_channel_id: str = ""
    tz: str = "Asia/Hong_Kong"

    def zoneinfo(self) -> tzinfo:
        try:
            return ZoneInfo(self.tz.strip() or "UTC")
        except ZoneInfoNotFoundError:
            return timezone.utc

    def parsed_think(self) -> bool | str | None:
        val = self.ollama_think.strip().lower()
        if not val:
            return None
        if val in ("false", "0", "off", "none", "no"):
            return False
        if val in ("true", "1", "on", "yes"):
            return True
        return val

    @staticmethod
    def _parse_id_set(raw: str) -> set[int]:
        if not raw.strip():
            return set()
        result: set[int] = set()
        for part in raw.split(","):
            part = part.strip()
            if part.isdigit():
                result.add(int(part))
        return result

    def parsed_allowed_channels(self) -> set[int]:
        return self._parse_id_set(self.allowed_channel_ids)

    def parsed_allowed_dm_users(self) -> set[int]:
        return self._parse_id_set(self.allowed_dm_user_ids)

    def parsed_debug_fallback_channel_id(self) -> int | None:
        raw = self.debug_fallback_channel_id.strip()
        return int(raw) if raw.isdigit() else None

    def load_core_config(self) -> CoreConfig:
        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        return CoreConfig.model_validate(raw)
