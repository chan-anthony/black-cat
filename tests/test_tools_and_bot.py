from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import discord
import pytest

from src.config import BehaviorConfig
from src.main import BlackCatBot
from src.memory.db import MemoryDB
from src.ollama_client import OllamaClient
from src.tools import ToolHarness


def _make_harness(
    tmp_path: Path,
    *,
    allowed_channels: set[int] | None = None,
    allow_all_channels: bool = False,
    allow_dms: bool = False,
) -> tuple[ToolHarness, MemoryDB]:
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    client = MagicMock(spec=discord.Client)
    client.user = SimpleNamespace(id=999)
    retriever = MagicMock()
    harness = ToolHarness(
        client=client,
        db=db,
        retriever=retriever,
        behavior=BehaviorConfig(),
        bot_name="Black Cat",
        allowed_channels=allowed_channels or set(),
        allow_all_channels=allow_all_channels,
        allow_dms=allow_dms,
    )
    return harness, db


def test_channel_allowlist_fail_closed_and_dm_blocking(tmp_path: Path):
    harness, db = _make_harness(tmp_path)
    try:
        dm = MagicMock(spec=discord.DMChannel)
        guild_ch = SimpleNamespace(id=100)
        forum_thread = MagicMock(spec=discord.Thread)
        forum_thread.id = 201
        forum_thread.parent_id = 200

        # Default: fail-closed on guild channels AND DMs blocked
        assert harness._is_channel_allowed(dm) is False
        assert harness._is_channel_allowed(guild_ch) is False
        assert harness._is_channel_allowed(forum_thread) is False

        # Allow specific channel + forum parent
        harness.allowed_channels = {100, 200}
        assert harness._is_channel_allowed(guild_ch) is True
        assert harness._is_channel_allowed(forum_thread) is True
        assert harness._is_channel_allowed(dm) is False

        # Explicitly enable DMs
        harness.allow_dms = True
        assert harness._is_channel_allowed(dm) is True

        # Explicitly enable all guild channels
        harness.allowed_channels = set()
        harness.allow_all_channels = True
        assert harness._is_channel_allowed(guild_ch) is True
    finally:
        db.close()


@pytest.mark.asyncio
async def test_read_channel_returns_jump_urls_and_respects_budget(tmp_path: Path):
    harness, db = _make_harness(tmp_path, allowed_channels={12345})
    try:
        fake_channel = MagicMock(spec=discord.TextChannel)
        fake_channel.id = 12345
        fake_channel.guild = SimpleNamespace(id=77777)
        harness.client.get_channel.return_value = fake_channel

        for i in range(1, 16):
            db.save_message(
                message_id=str(5000 + i),
                channel_id="12345",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content=f"message number {i} " + ("x" * 200),
                reply_to_id=None,
                created_at=1700000000.0 + i,
            )

        raw = await harness.execute(
            "read_channel",
            {"channel_id": "12345", "limit": 15},
            default_channel_id="12345",
        )
        data = json.loads(raw)
        assert data["ok"] is True
        assert data["oldest_message_id"] is not None
        assert len(data["messages"]) < 15  # Trimmed by 2800-char budget
        assert data["messages"][-1]["url"] == "https://discord.com/channels/77777/12345/5015"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_read_forum_posts_lists_threads(tmp_path: Path):
    harness, db = _make_harness(tmp_path, allowed_channels={3000})
    try:
        t1 = SimpleNamespace(
            id=3001,
            name="First Post",
            applied_tags=[SimpleNamespace(name="help")],
            message_count=5,
            last_message_id=9001,
        )
        t2 = SimpleNamespace(
            id=3002,
            name="Newer Post",
            applied_tags=[],
            message_count=2,
            last_message_id=9005,
        )
        forum = MagicMock(spec=discord.ForumChannel)
        forum.id = 3000
        forum.name = "support"
        forum.guild = SimpleNamespace(id=77777)
        forum.threads = [t1, t2]
        harness.client.get_channel.return_value = forum

        raw = await harness.execute(
            "read_channel",
            {"channel_id": "3000", "limit": 2},
            default_channel_id="3000",
        )
        data = json.loads(raw)
        assert data["ok"] is True
        assert data["type"] == "forum"
        assert [p["post_id"] for p in data["posts"]] == ["3002", "3001"]
        assert data["posts"][1]["tags"] == ["help"]
    finally:
        db.close()


def test_clean_content_normalizes_emojis_stickers_and_forwards():
    msg = SimpleNamespace(
        clean_content="hello <:catjam:123456> <a:wave:999>",
        message_snapshots=[SimpleNamespace(content="forwarded secret", attachments=[])],
        stickers=[SimpleNamespace(name="happy_cat")],
        attachments=[SimpleNamespace(filename="photo.png")],
    )
    cleaned = BlackCatBot._clean_content(msg)
    assert ":catjam:" in cleaned
    assert ":wave:" in cleaned
    assert '<:catjam:123456>' not in cleaned
    assert '[forwarded: "forwarded secret"]' in cleaned
    assert "[sticker: happy_cat]" in cleaned
    assert "[attached: photo.png]" in cleaned


def test_compact_old_tool_results_keeps_newest_intact():
    conv = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_name": "read_channel", "content": "A" * 5000},
        {"role": "tool", "tool_name": "read_channel", "content": "B" * 1000},
    ]
    BlackCatBot._compact_old_tool_results(conv, max_chars=2000)
    assert "compacted" in conv[2]["content"]
    assert conv[3]["content"] == "B" * 1000


def test_is_continuing_conversation(tmp_path: Path):
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        bot_stub = SimpleNamespace(db=db)
        # Bot spoke, then user replied right after -> True
        db.save_message(
            message_id="1",
            channel_id="c1",
            author_id="bot",
            author_name="Black Cat",
            is_bot=True,
            content="hi!",
            reply_to_id=None,
            created_at=100.0,
        )
        db.save_message(
            message_id="2",
            channel_id="c1",
            author_id="u1",
            author_name="Alice",
            is_bot=False,
            content="how are you?",
            reply_to_id=None,
            created_at=105.0,
        )
        assert BlackCatBot._is_continuing_conversation(bot_stub, "c1") is True

        # Another user starts talking to Alice -> False (not continuing directly after bot)
        db.save_message(
            message_id="3",
            channel_id="c1",
            author_id="u2",
            author_name="Bob",
            is_bot=False,
            content="hey Alice",
            reply_to_id=None,
            created_at=110.0,
        )
        assert BlackCatBot._is_continuing_conversation(bot_stub, "c1") is False
    finally:
        db.close()


def test_ollama_parse_json_handles_fenced_blocks():
    assert OllamaClient._parse_json('{"ok": true}') == {"ok": True}
    assert OllamaClient._parse_json('```json\n{"mood": "chill"}\n```') == {"mood": "chill"}
    assert OllamaClient._parse_json("not json") is None
