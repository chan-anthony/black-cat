from __future__ import annotations

from datetime import timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from src.config import Settings


def test_default_settings_are_fail_closed(monkeypatch):
    monkeypatch.delenv("ALLOWED_CHANNEL_IDS", raising=False)
    monkeypatch.delenv("ALLOW_ALL_CHANNELS", raising=False)
    monkeypatch.delenv("ALLOWED_DM_USER_IDS", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.delenv("OLLAMA_THINK", raising=False)

    s = Settings(_env_file=None)
    assert s.parsed_allowed_channels() == set()
    assert s.allow_all_channels is False
    assert s.parsed_allowed_dm_users() == set()
    assert s.decision_debug is False
    assert s.ollama_num_ctx == 16384
    assert s.ollama_think == "medium"


def test_parsed_allowed_channels():
    s = Settings(_env_file=None, allowed_channel_ids="123, 456, invalid, 789 ")
    assert s.parsed_allowed_channels() == {123, 456, 789}


def test_parsed_allowed_dm_users():
    s = Settings(_env_file=None, allowed_dm_user_ids="111, 222, nope, 333 ")
    assert s.parsed_allowed_dm_users() == {111, 222, 333}


def test_parsed_debug_fallback_channel_id():
    assert Settings(_env_file=None, debug_fallback_channel_id="").parsed_debug_fallback_channel_id() is None
    assert Settings(_env_file=None, debug_fallback_channel_id="  abc ").parsed_debug_fallback_channel_id() is None
    assert Settings(_env_file=None, debug_fallback_channel_id=" 999888 ").parsed_debug_fallback_channel_id() == 999888


def test_parsed_think_levels():
    assert Settings(_env_file=None, ollama_think="false").parsed_think() is False
    assert Settings(_env_file=None, ollama_think="off").parsed_think() is False
    assert Settings(_env_file=None, ollama_think="true").parsed_think() is True
    assert Settings(_env_file=None, ollama_think="low").parsed_think() == "low"
    assert Settings(_env_file=None, ollama_think="medium").parsed_think() == "medium"
    assert Settings(_env_file=None, ollama_think="").parsed_think() is None


def test_timezone_parsing():
    s_hk = Settings(_env_file=None, tz="Asia/Hong_Kong")
    assert s_hk.zoneinfo() == ZoneInfo("Asia/Hong_Kong")

    s_bad = Settings(_env_file=None, tz="Invalid/Zone")
    assert s_bad.zoneinfo() == timezone.utc


def test_load_core_yaml():
    s = Settings(_env_file=None, config_path=Path("config/core.yaml"))
    core = s.load_core_config()
    assert core.behavior.debounce_seconds > 0
    assert core.behavior.max_tool_steps >= 1
    assert "{bot_name}" in core.core_prompt


def test_core_prompt_grounds_discord_only_world():
    s = Settings(_env_file=None, config_path=Path("config/core.yaml"))
    prompt = s.load_core_config().core_prompt.lower()
    assert "strictly inside discord chat" in prompt
    assert "second-hand" in prompt
    assert "games" in prompt
    assert "outside discord" in prompt
    assert "how to be human here" not in prompt
