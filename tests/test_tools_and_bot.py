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
    allowed_dm_users: set[int] | None = None,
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
        allowed_dm_users=allowed_dm_users,
    )
    return harness, db


def test_channel_allowlist_fail_closed_and_dm_blocking(tmp_path: Path):
    harness, db = _make_harness(tmp_path)
    try:
        dm_alice = MagicMock(spec=discord.DMChannel)
        dm_alice.recipient = SimpleNamespace(id=42)
        dm_bob = MagicMock(spec=discord.DMChannel)
        dm_bob.recipient = SimpleNamespace(id=99)
        dm_no_recipient = MagicMock(spec=discord.DMChannel)
        dm_no_recipient.recipient = None
        guild_ch = SimpleNamespace(id=100)
        forum_thread = MagicMock(spec=discord.Thread)
        forum_thread.id = 201
        forum_thread.parent_id = 200

        # Default: fail-closed on guild channels AND DMs blocked
        assert harness._is_channel_allowed(dm_alice) is False
        assert harness._is_channel_allowed(dm_bob) is False
        assert harness._is_channel_allowed(guild_ch) is False
        assert harness._is_channel_allowed(forum_thread) is False

        # Allow specific channel + forum parent
        harness.allowed_channels = {100, 200}
        assert harness._is_channel_allowed(guild_ch) is True
        assert harness._is_channel_allowed(forum_thread) is True
        assert harness._is_channel_allowed(dm_alice) is False

        # Allow specific DM user IDs only
        harness.allowed_dm_users = {42}
        assert harness._is_channel_allowed(dm_alice) is True
        assert harness._is_channel_allowed(dm_bob) is False
        assert harness._is_channel_allowed(dm_no_recipient) is False
        assert harness._is_channel_allowed(dm_no_recipient, author_id=42) is True
        assert harness._is_channel_allowed(dm_no_recipient, author_id=99) is False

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


def test_clean_content_extracts_embeds():
    embed = SimpleNamespace(
        title="Build Passed",
        description="main branch is green",
        fields=[SimpleNamespace(name="Commit", value="abc123")],
    )
    msg = SimpleNamespace(
        clean_content="",
        message_snapshots=[],
        stickers=[],
        attachments=[],
        embeds=[embed],
    )
    cleaned = BlackCatBot._clean_content(msg)
    assert "[embed: Build Passed | main branch is green | Commit: abc123]" == cleaned


@pytest.mark.asyncio
async def test_on_message_saves_external_bot_and_webhook_without_waking_agent(tmp_path: Path, monkeypatch):
    harness, db = _make_harness(tmp_path, allowed_channels={100})
    try:
        bot = BlackCatBot.__new__(BlackCatBot)
        bot.db = db
        bot.harness = harness
        bot.behavior = BehaviorConfig()
        bot._debounce_tasks = {}
        bot._pending_direct = {}
        bot._pending_images = {}
        bot._emoji_cache = {}
        monkeypatch.setattr(BlackCatBot, "user", property(lambda self: SimpleNamespace(id=999)))

        channel = SimpleNamespace(id=100)
        webhook_msg = SimpleNamespace(
            id=8001,
            channel=channel,
            author=SimpleNamespace(id=555, display_name="DeployBot", bot=True),
            webhook_id=7777,
            clean_content="",
            content="",
            reference=None,
            message_snapshots=[],
            stickers=[],
            attachments=[],
            embeds=[SimpleNamespace(title="Deploy v1.2", description="Completed in 12s", fields=[])],
            mentions=[],
        )

        await bot.on_message(webhook_msg)

        saved = db.get_message("8001")
        assert saved is not None
        assert saved.is_bot is False
        assert saved.is_external_bot is True
        assert "Deploy v1.2" in saved.content
        assert bot._debounce_tasks == {}
        assert bot._pending_direct == {}
    finally:
        db.close()


def test_prompt_and_consolidator_label_external_bots(tmp_path: Path):
    from src.memory.consolidator import MemoryConsolidator
    from src.memory.db import MessageRecord
    from src.prompt_builder import build_turn_prompt

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        msgs = [
            MessageRecord(
                id="1",
                channel_id="100",
                author_id="wh1",
                author_name="GitHub",
                is_bot=False,
                is_external_bot=True,
                content="[embed: Release v2.0]",
                reply_to_id=None,
                created_at=1700000000.0,
            ),
            MessageRecord(
                id="2",
                channel_id="100",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                is_external_bot=False,
                content="nice release!",
                reply_to_id=None,
                created_at=1700000010.0,
            ),
        ]
        transcript = MemoryConsolidator._format_transcript(msgs)
        assert "GitHub [bot]: [embed: Release v2.0]" in transcript
        assert "Alice [uid=u1]: nice release!" in transcript

        prompt = build_turn_prompt(
            server_name="Test",
            channel_id="100",
            channel_name="general",
            is_dm=False,
            directly_addressed=True,
            seconds_since_last_reply=None,
            accessible_channels=[],
            self_state=db.get_self_state(),
            profiles=[],
            memories=[],
            recent_messages=msgs,
        )
        assert "GitHub [bot]: [embed: Release v2.0]" in prompt
        assert "Alice: nice release!" in prompt
    finally:
        db.close()


@pytest.mark.asyncio
async def test_consolidator_summarizes_external_bot_and_updates_self_state(tmp_path: Path):
    from unittest.mock import AsyncMock

    from src.memory.consolidator import MemoryConsolidator

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        for i in range(5):
            db.save_message(
                message_id=str(9000 + i),
                channel_id="100",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content=f"chatting {i}",
                reply_to_id=None,
                created_at=1700000000.0 + i,
            )
        db.save_message(
            message_id="9005",
            channel_id="100",
            author_id="wh1",
            author_name="GitHub",
            is_bot=False,
            is_external_bot=True,
            content="[embed: Release v2.0]",
            reply_to_id=None,
            created_at=1700000010.0,
        )

        embedder = MagicMock()
        embedder.embed_batch = AsyncMock(return_value=[[1.0, 0.0, 0.0, 0.0]])
        ollama = MagicMock()
        ollama.chat_json = AsyncMock(
            return_value={
                "memories": [
                    {"content": "GitHub announced Release v2.0", "importance": 7, "user_ids": []}
                ],
                "user_updates": [
                    {
                        "user_id": "wh1",
                        "display_name": "GitHub",
                        "new_facts": ["is a webhook"],
                        "relationship_notes": "bot",
                        "affinity_delta": 0.1,
                    },
                    {
                        "user_id": "u1",
                        "display_name": "Alice",
                        "new_facts": ["excited for v2.0"],
                        "relationship_notes": "friendly",
                        "affinity_delta": 0.1,
                    },
                ],
                "mood": "curious and upbeat",
            }
        )

        consolidator = MemoryConsolidator(
            db=db,
            embedder=embedder,
            ollama=ollama,
            behavior=BehaviorConfig(min_messages_to_consolidate=6),
            bot_name="Black Cat",
        )
        await consolidator._consolidate_channel("100")

        assert db.get_unconsolidated_messages("100") == []
        assert len(db.get_recent_memories(limit=5)) == 1
        assert db.get_user_profiles(["wh1"]) == []  # External bot skipped
        assert len(db.get_user_profiles(["u1"])) == 1
        state = db.get_self_state()
        assert state.mood == "curious and upbeat"
        assert state.consolidated_msg_count == 6
    finally:
        db.close()


@pytest.mark.asyncio
async def test_ollama_is_model_loaded_checks_api_ps():
    from unittest.mock import AsyncMock

    client = OllamaClient(base_url="http://localhost:11434", model="muse-glimmer-1.5:30b")
    try:
        resp_loaded = MagicMock()
        resp_loaded.raise_for_status = MagicMock()
        resp_loaded.json.return_value = {"models": [{"name": "muse-glimmer-1.5:30b"}]}
        client._client.get = AsyncMock(return_value=resp_loaded)
        assert await client.is_model_loaded() is True

        resp_other = MagicMock()
        resp_other.raise_for_status = MagicMock()
        resp_other.json.return_value = {"models": [{"name": "other-model:7b"}]}
        client._client.get = AsyncMock(return_value=resp_other)
        assert await client.is_model_loaded() is False

        resp_empty = MagicMock()
        resp_empty.raise_for_status = MagicMock()
        resp_empty.json.return_value = {"models": []}
        client._client.get = AsyncMock(return_value=resp_empty)
        assert await client.is_model_loaded() is False

        client._client.get = AsyncMock(side_effect=RuntimeError("connection refused"))
        assert await client.is_model_loaded() is False
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_sync_presence_switches_between_idle_and_online():
    from unittest.mock import AsyncMock

    bot = BlackCatBot.__new__(BlackCatBot)
    bot.settings = SimpleNamespace(ollama_model="muse-glimmer-1.5:30b")
    bot._current_status = None
    bot.change_presence = AsyncMock()
    bot.ollama = SimpleNamespace(is_model_loaded=AsyncMock(return_value=False))

    # Model not mounted -> Idle
    status = await bot._sync_presence()
    assert status == discord.Status.idle
    bot.change_presence.assert_awaited_once_with(status=discord.Status.idle)

    # Calling again while still not mounted -> no duplicate presence update
    await bot._sync_presence()
    assert bot.change_presence.await_count == 1

    # Model mounted -> Online
    bot.ollama.is_model_loaded = AsyncMock(return_value=True)
    status = await bot._sync_presence()
    assert status == discord.Status.online
    assert bot.change_presence.await_count == 2
    bot.change_presence.assert_awaited_with(status=discord.Status.online)


def _make_agent_loop_bot(tmp_path: Path, ollama_replies: list[dict | None]):
    from datetime import timezone
    from unittest.mock import AsyncMock

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    db.save_message(
        message_id="1001",
        channel_id="555",
        author_id="u1",
        author_name="Alice",
        is_bot=False,
        content="hey can you check that channel?",
        reply_to_id=None,
        created_at=1700000000.0,
    )

    bot = BlackCatBot.__new__(BlackCatBot)
    bot.db = db
    bot.behavior = BehaviorConfig(max_tool_steps=4)
    bot.settings = SimpleNamespace(ollama_num_ctx=8192, bot_name="Black Cat")
    bot.system_prompt = "sys"
    bot.tz = timezone.utc
    bot.allow_all_channels = False
    bot.allowed_channels = {555}
    bot._seeded_channels = {555}
    bot.retriever = SimpleNamespace(recall=AsyncMock(return_value=[]))
    bot._list_accessible_channels = MagicMock(return_value=[])
    bot._call_ollama_step = AsyncMock(side_effect=ollama_replies)
    bot.harness = MagicMock()
    bot.harness._parse_args = ToolHarness._parse_args
    bot.harness.execute = AsyncMock(return_value='{"ok": true}')

    channel = SimpleNamespace(id=555, name="general", guild=SimpleNamespace(name="Test"))
    return bot, db, channel


@pytest.mark.asyncio
async def test_agent_loop_ignore_tool_does_not_send_message(tmp_path: Path):
    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "ignore", "arguments": {"reason": "just small talk"}}}
                ],
            }
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=False,
            seconds_since_reply=None,
            pending_images=[],
        )
        assert bot._call_ollama_step.await_count == 1
        bot.harness.execute.assert_not_awaited()
        thoughts = db.get_recent_internal_thoughts("555")
        assert [t.thought for t in thoughts] == ["just small talk"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_loop_ambient_plain_text_saved_as_thought_not_sent(tmp_path: Path):
    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "interesting, I'll let others chime in first",
                "tool_calls": [],
            }
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=False,
            seconds_since_reply=None,
            pending_images=[],
        )
        bot.harness.execute.assert_not_awaited()
        thoughts = db.get_recent_internal_thoughts("555")
        assert [t.thought for t in thoughts] == ["interesting, I'll let others chime in first"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_add_reaction_updates_last_bot_reaction_at(tmp_path: Path):
    from unittest.mock import AsyncMock

    harness, db = _make_harness(tmp_path, allowed_channels={12345})
    try:
        fake_msg = MagicMock()
        fake_msg.add_reaction = AsyncMock()
        fake_channel = MagicMock(spec=discord.TextChannel)
        fake_channel.id = 12345
        fake_channel.fetch_message = AsyncMock(return_value=fake_msg)
        harness.client.get_channel.return_value = fake_channel

        raw = await harness.execute(
            "add_reaction",
            {"channel_id": "12345", "message_id": "99999", "emoji": "👀"},
            default_channel_id="12345",
        )
        assert json.loads(raw)["ok"] is True
        assert db.get_last_bot_reaction_at("12345") > 0.0
    finally:
        db.close()


def test_prompt_and_consolidator_include_private_thoughts_and_reaction_context(tmp_path: Path):
    from src.memory.consolidator import MemoryConsolidator
    from src.memory.db import InternalThought, MessageRecord
    from src.prompt_builder import build_turn_prompt

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        msgs = [
            MessageRecord(
                id="1",
                channel_id="100",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content="just got a new cat!",
                reply_to_id=None,
                created_at=1700000000.0,
            ),
            MessageRecord(
                id="2",
                channel_id="100",
                author_id="u2",
                author_name="Bob",
                is_bot=False,
                content="aww what's its name?",
                reply_to_id=None,
                created_at=1700000020.0,
            ),
        ]
        thoughts = [
            InternalThought(
                id=1,
                channel_id="100",
                thought="cute! letting others react first",
                created_at=1700000010.0,
            )
        ]
        transcript = MemoryConsolidator._format_transcript(msgs, thoughts)
        lines = transcript.splitlines()
        assert lines == [
            "Alice [uid=u1]: just got a new cat!",
            "[YOUR PRIVATE THOUGHT]: cute! letting others react first",
            "Bob [uid=u2]: aww what's its name?",
        ]

        prompt = build_turn_prompt(
            server_name="Test",
            channel_id="100",
            channel_name="general",
            is_dm=False,
            directly_addressed=False,
            seconds_since_last_reply=180.0,
            seconds_since_last_reaction=45.0,
            accessible_channels=[],
            self_state=db.get_self_state(),
            profiles=[],
            memories=[],
            recent_messages=msgs,
            recent_thoughts=thoughts,
        )
        assert "Last time you spoke here: 3m ago" in prompt
        assert "Last time you reacted here: 45s ago" in prompt
        assert "Newest message:" in prompt
        assert "=== YOUR RECENT PRIVATE THOUGHTS HERE ===" in prompt
        assert "cute! letting others react first" in prompt
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_loop_sends_plain_text_after_read_channel(tmp_path: Path):
    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "read_channel", "arguments": {"channel_id": "555"}}}
                ],
            },
            {
                "content": "yeah I remember that!",
                "tool_calls": [],
            },
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=True,
            seconds_since_reply=None,
            pending_images=[],
        )
        assert bot.harness.execute.await_count == 2
        bot.harness.execute.assert_any_await(
            "read_channel", {"channel_id": "555"}, default_channel_id="555"
        )
        bot.harness.execute.assert_any_await(
            "send_message",
            {"channel_id": "555", "text": "yeah I remember that!"},
            default_channel_id="555",
        )
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_loop_does_not_send_trailing_text_after_send_message(tmp_path: Path):
    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "send_message",
                            "arguments": {"channel_id": "555", "text": "got it!"},
                        }
                    }
                ],
            },
            {
                "content": "Done replying.",
                "tool_calls": [],
            },
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=True,
            seconds_since_reply=None,
            pending_images=[],
        )
        assert bot.harness.execute.await_count == 1
        bot.harness.execute.assert_awaited_once_with(
            "send_message",
            {"channel_id": "555", "text": "got it!"},
            default_channel_id="555",
        )
    finally:
        db.close()


def test_tool_order_inverts_for_unsolicited_turns_only():
    from src.tools import TOOL_DEFINITIONS, UNSOLICITED_TOOL_DEFINITIONS, get_tool_definitions

    solicited = get_tool_definitions(unsolicited=False)
    unsolicited = get_tool_definitions(unsolicited=True)

    assert solicited is TOOL_DEFINITIONS
    assert unsolicited is UNSOLICITED_TOOL_DEFINITIONS

    solicited_names = [t["function"]["name"] for t in solicited]
    unsolicited_names = [t["function"]["name"] for t in unsolicited]

    assert set(solicited_names) == set(unsolicited_names)
    assert solicited_names[0] == "send_message"
    assert solicited_names[-1] == "ignore"
    assert unsolicited_names[0] == "ignore"
    assert unsolicited_names[-2:] == ["send_message", "add_reaction"]


def test_prompt_framing_inverts_only_on_unsolicited_turns(tmp_path: Path):
    from src.memory.db import MessageRecord
    from src.prompt_builder import build_turn_prompt

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        msgs = [
            MessageRecord(
                id="1",
                channel_id="100",
                author_id="bot",
                author_name="Black Cat",
                is_bot=True,
                content="nice",
                reply_to_id=None,
                created_at=1700000000.0,
            ),
            MessageRecord(
                id="2",
                channel_id="100",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content="just grabbed lunch",
                reply_to_id=None,
                created_at=1700000020.0,
            ),
        ]

        unsolicited_prompt = build_turn_prompt(
            server_name="Test",
            channel_id="100",
            channel_name="general",
            is_dm=False,
            directly_addressed=False,
            seconds_since_last_reply=20.0,
            accessible_channels=[],
            self_state=db.get_self_state(),
            profiles=[],
            memories=[],
            recent_messages=msgs,
            image_message_ids=["2"],
        )
        assert "Default action: call `ignore`" in unsolicited_prompt
        assert "Do NOT use `add_reaction` as a polite acknowledgment" in unsolicited_prompt
        assert "Recent presence here: you sent 1 of the last 2 messages." in unsolicited_prompt
        assert "You can still call `ignore` afterward" in unsolicited_prompt

        direct_prompt = build_turn_prompt(
            server_name="Test",
            channel_id="100",
            channel_name="general",
            is_dm=False,
            directly_addressed=True,
            seconds_since_last_reply=20.0,
            accessible_channels=[],
            self_state=db.get_self_state(),
            profiles=[],
            memories=[],
            recent_messages=msgs,
        )
        assert "Decide what you want to do now: call tools to act" in direct_prompt
        assert "Default action: call `ignore`" not in direct_prompt
        assert "Recent presence here:" not in direct_prompt
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_loop_passes_inverted_tools_only_when_unsolicited(tmp_path: Path):
    from src.tools import TOOL_DEFINITIONS, UNSOLICITED_TOOL_DEFINITIONS

    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {"content": "", "tool_calls": [{"function": {"name": "ignore", "arguments": {"reason": "quiet"}}}]},
            {"content": "hey!", "tool_calls": []},
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=False,
            seconds_since_reply=None,
            pending_images=[],
        )
        assert bot._call_ollama_step.await_args_list[0].kwargs["tools"] is UNSOLICITED_TOOL_DEFINITIONS

        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=True,
            seconds_since_reply=None,
            pending_images=[],
        )
        assert bot._call_ollama_step.await_args_list[1].kwargs["tools"] is TOOL_DEFINITIONS
    finally:
        db.close()


@pytest.mark.asyncio
async def test_decision_debug_logs_prompt_mode_and_thinking(tmp_path: Path, caplog):
    import logging

    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "thinking": "nobody asked me anything, better stay quiet",
                "tool_calls": [
                    {"function": {"name": "ignore", "arguments": {"reason": "casual chat"}}}
                ],
            }
        ],
    )
    bot.settings.decision_debug = True
    try:
        with caplog.at_level(logging.INFO, logger="black-cat"):
            await bot._run_agent_loop(
                channel=channel,
                is_dm=False,
                directly_addressed=False,
                seconds_since_reply=12.0,
                pending_images=[],
            )
        joined = "\n".join(rec.message for rec in caplog.records)
        assert "[DECISION]" in joined
        assert "mode=unsolicited" in joined
        assert "['ignore'," in joined
        assert "nobody asked me anything, better stay quiet" in joined
        assert "=== CURRENT DISCORD CONTEXT ===" in joined
    finally:
        db.close()


@pytest.mark.asyncio
async def test_decision_debug_false_still_logs_model_thinking(tmp_path: Path, caplog):
    import logging

    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "thinking": "just casual banter between two friends, staying quiet",
                "tool_calls": [
                    {"function": {"name": "ignore", "arguments": {"reason": "casual chat"}}}
                ],
            }
        ],
    )
    bot.settings.decision_debug = False
    try:
        with caplog.at_level(logging.INFO, logger="black-cat"):
            await bot._run_agent_loop(
                channel=channel,
                is_dm=False,
                directly_addressed=False,
                seconds_since_reply=12.0,
                pending_images=[],
            )
        joined = "\n".join(rec.message for rec in caplog.records)
        assert "[TURN START]" in joined
        assert "[TURN END]" in joined
        assert "--- [THINKING] step 1 ---" in joined
        assert "--- [TOOLS] step 1: ['ignore'] ---" in joined
        assert "just casual banter between two friends, staying quiet" in joined
        assert "[DECISION]" not in joined
        assert "=== CURRENT DISCORD CONTEXT ===" not in joined
    finally:
        db.close()


@pytest.mark.asyncio
async def test_evaluate_channel_cooldown_skips_unsolicited_but_allows_direct_and_continuing(tmp_path: Path):
    import time
    from unittest.mock import AsyncMock

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        now = time.time()
        db.save_message(
            message_id="1",
            channel_id="555",
            author_id="bot",
            author_name="Black Cat",
            is_bot=True,
            content="earlier reply",
            reply_to_id=None,
            created_at=now - 10.0,
        )
        db.save_message(
            message_id="2",
            channel_id="555",
            author_id="u1",
            author_name="Alice",
            is_bot=False,
            content="hey Bob",
            reply_to_id=None,
            created_at=now - 5.0,
        )
        db.save_message(
            message_id="3",
            channel_id="555",
            author_id="u2",
            author_name="Bob",
            is_bot=False,
            content="yo Alice",
            reply_to_id=None,
            created_at=now - 2.0,
        )
        db.update_last_bot_reply_at("555", now - 5.0)

        bot = BlackCatBot.__new__(BlackCatBot)
        bot.db = db
        bot.behavior = BehaviorConfig(channel_cooldown_seconds=25.0)
        bot._pending_direct = {}
        bot._pending_images = {}
        bot._run_agent_loop = AsyncMock()
        channel = SimpleNamespace(id=555, name="general")

        # 1. Unsolicited, not continuing, within cooldown -> skipped
        await bot._evaluate_channel(channel)
        bot._run_agent_loop.assert_not_awaited()

        # 2. Directly addressed within cooldown -> runs
        bot._pending_direct[555] = True
        await bot._evaluate_channel(channel)
        assert bot._run_agent_loop.await_count == 1
        assert bot._run_agent_loop.await_args.kwargs["directly_addressed"] is True

        # 3. Continuing conversation (bot spoke, then single user replied) -> bypasses cooldown
        db.save_message(
            message_id="4",
            channel_id="555",
            author_id="bot",
            author_name="Black Cat",
            is_bot=True,
            content="still here",
            reply_to_id=None,
            created_at=now - 1.5,
        )
        db.save_message(
            message_id="5",
            channel_id="555",
            author_id="u1",
            author_name="Alice",
            is_bot=False,
            content="oh nice",
            reply_to_id=None,
            created_at=now - 1.0,
        )
        await bot._evaluate_channel(channel)
        assert bot._run_agent_loop.await_count == 2
        assert bot._run_agent_loop.await_args.kwargs["directly_addressed"] is False
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_loop_unsolicited_save_image_note_then_ignore_stays_quiet(tmp_path: Path):
    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "save_image_note",
                            "arguments": {"message_id": "1001", "description": "a photo of lunch"},
                        }
                    }
                ],
            },
            {
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "ignore",
                            "arguments": {"reason": "saved image note; casual chat between others"},
                        }
                    }
                ],
            },
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=False,
            seconds_since_reply=120.0,
            pending_images=[("1001", "fakeb64")],
        )
        assert bot._call_ollama_step.await_count == 2
        bot.harness.execute.assert_awaited_once_with(
            "save_image_note",
            {"message_id": "1001", "description": "a photo of lunch"},
            default_channel_id="555",
        )
        thoughts = db.get_recent_internal_thoughts("555")
        assert [t.thought for t in thoughts] == ["saved image note; casual chat between others"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_loop_same_step_save_image_note_and_ignore_executes_note_and_stops(tmp_path: Path):
    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "save_image_note",
                            "arguments": {"message_id": "1001", "description": "a cat sticker"},
                        }
                    },
                    {
                        "function": {
                            "name": "ignore",
                            "arguments": {"reason": "cute sticker, staying quiet"},
                        }
                    },
                ],
            }
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=False,
            seconds_since_reply=120.0,
            pending_images=[("1001", "fakeb64")],
        )
        assert bot._call_ollama_step.await_count == 1
        bot.harness.execute.assert_awaited_once_with(
            "save_image_note",
            {"message_id": "1001", "description": "a cat sticker"},
            default_channel_id="555",
        )
        thoughts = db.get_recent_internal_thoughts("555")
        assert [t.thought for t in thoughts] == ["cute sticker, staying quiet"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_loop_unsolicited_plain_text_after_read_channel_does_not_send_message(tmp_path: Path):
    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "read_channel", "arguments": {"channel_id": "555"}}}
                ],
            },
            {
                "content": "checked context, nothing needs my input",
                "tool_calls": [],
            },
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=False,
            seconds_since_reply=300.0,
            pending_images=[],
        )
        # Only read_channel executed; plain text must NOT fall back to send_message on unsolicited turns
        bot.harness.execute.assert_awaited_once_with(
            "read_channel", {"channel_id": "555"}, default_channel_id="555"
        )
        thoughts = db.get_recent_internal_thoughts("555")
        assert [t.thought for t in thoughts] == ["checked context, nothing needs my input"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_agent_loop_ignore_with_empty_reason_stays_silent_without_saving_empty_thought(tmp_path: Path):
    bot, db, channel = _make_agent_loop_bot(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "ignore", "arguments": {"reason": "   "}}}
                ],
            }
        ],
    )
    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=False,
            directly_addressed=False,
            seconds_since_reply=None,
            pending_images=[],
        )
        bot.harness.execute.assert_not_awaited()
        assert db.get_recent_internal_thoughts("555") == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_send_message_falls_back_to_debug_channel_when_missing_send_permission(tmp_path: Path):
    import json
    from unittest.mock import AsyncMock, MagicMock

    class _FakeChannel(discord.abc.Messageable):
        def __init__(self, cid: int, name: str, *, can_send: bool = True):
            self.id = cid
            self.name = name
            self.guild = SimpleNamespace(id=123456, me=object())
            self._can_send = can_send
            self.sent_payloads: list[dict] = []

        async def _get_channel(self):
            return self

        def permissions_for(self, member):
            return SimpleNamespace(send_messages=self._can_send, send_messages_in_threads=self._can_send)

        async def send(self, content=None, reference=None):
            self.sent_payloads.append({"content": content, "reference": reference})
            return SimpleNamespace(id=777001, content=content)

    readonly_ch = _FakeChannel(555, "announcements", can_send=False)
    debug_ch = _FakeChannel(999, "bot-debug", can_send=True)
    client = MagicMock()
    client.user = SimpleNamespace(id=1)
    client.get_channel.side_effect = lambda cid: {555: readonly_ch, 999: debug_ch}.get(cid)
    client.fetch_channel = AsyncMock(return_value=None)

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        db.save_message(
            message_id="888001",
            channel_id="555",
            author_id="u1",
            author_name="Alice",
            is_bot=False,
            content="big server update!",
            reply_to_id=None,
            created_at=100.0,
        )
        harness = ToolHarness(
            client=client,
            db=db,
            retriever=MagicMock(),
            behavior=BehaviorConfig(typing_min_seconds=0.0, typing_max_seconds=0.0),
            bot_name="Black Cat",
            allowed_channels={555},  # Note: debug channel 999 does NOT need to be in allowed_channels
            debug_fallback_channel_id=999,
        )
        raw = await harness.execute(
            "send_message",
            {"channel_id": "555", "text": "that announcement is awesome!"},
            default_channel_id="555",
        )
        res = json.loads(raw)
        assert res["ok"] is True
        assert res["channel_id"] == "999"
        assert res["fallback_from"] == "555"
        assert readonly_ch.sent_payloads == []
        assert len(debug_ch.sent_payloads) == 1
        assert (
            debug_ch.sent_payloads[0]["content"]
            == "Replying to https://discord.com/channels/123456/555/888001\nthat announcement is awesome!"
        )
        assert db.get_last_bot_reply_at("555") > 0
        # Fallback reply is also recorded in original channel's working memory (without debug prefix)
        saved_fallback = db.get_message("777001")
        assert saved_fallback is not None
        assert saved_fallback.channel_id == "555"
        assert saved_fallback.is_bot is True
        assert saved_fallback.content == "that announcement is awesome!"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_send_message_falls_back_to_debug_channel_on_discord_forbidden(tmp_path: Path):
    import json
    from unittest.mock import AsyncMock, MagicMock

    class _NoopTyping:
        async def __aenter__(self):
            return None

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _ForbiddenChannel(discord.abc.Messageable):
        def __init__(self, cid: int, name: str):
            self.id = cid
            self.name = name
            self.guild = SimpleNamespace(id=123456)

        async def _get_channel(self):
            return self

        def typing(self):
            return _NoopTyping()

        async def send(self, content=None, reference=None):
            resp = SimpleNamespace(status=403, reason="Forbidden")
            raise discord.Forbidden(resp, "Missing Permissions")

    class _DebugChannel(discord.abc.Messageable):
        def __init__(self, cid: int, name: str):
            self.id = cid
            self.name = name
            self.sent_payloads: list[str] = []

        async def _get_channel(self):
            return self

        async def send(self, content=None, reference=None):
            self.sent_payloads.append(content)
            return SimpleNamespace(id=777002, content=content)

    target_ch = _ForbiddenChannel(555, "readonly")
    debug_ch = _DebugChannel(999, "bot-debug")
    client = MagicMock()
    client.user = SimpleNamespace(id=1)
    client.get_channel.side_effect = lambda cid: {555: target_ch, 999: debug_ch}.get(cid)
    client.fetch_channel = AsyncMock(return_value=None)

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        harness = ToolHarness(
            client=client,
            db=db,
            retriever=MagicMock(),
            behavior=BehaviorConfig(typing_min_seconds=0.0, typing_max_seconds=0.0),
            bot_name="Black Cat",
            allowed_channels={555},
            debug_fallback_channel_id=999,
        )
        raw = await harness.execute(
            "send_message",
            {"channel_id": "555", "text": "hello from forbidden channel", "reply_to_message_id": "888777"},
            default_channel_id="555",
        )
        res = json.loads(raw)
        assert res["ok"] is True
        assert res["channel_id"] == "999"
        assert res["fallback_from"] == "555"
        assert len(debug_ch.sent_payloads) == 1
        assert "https://discord.com/channels/123456/555/888777" in debug_ch.sent_payloads[0]
        assert "hello from forbidden channel" in debug_ch.sent_payloads[0]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_send_message_without_write_permission_errors_when_no_fallback_configured(tmp_path: Path):
    import json
    from unittest.mock import AsyncMock, MagicMock

    class _ReadOnlyChannel(discord.abc.Messageable):
        def __init__(self, cid: int, name: str):
            self.id = cid
            self.name = name
            self.guild = SimpleNamespace(me=object())

        async def _get_channel(self):
            return self

        def permissions_for(self, member):
            return SimpleNamespace(send_messages=False, send_messages_in_threads=False)

    readonly_ch = _ReadOnlyChannel(555, "announcements")
    client = MagicMock()
    client.user = SimpleNamespace(id=1)
    client.get_channel.return_value = readonly_ch
    client.fetch_channel = AsyncMock(return_value=None)

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        harness = ToolHarness(
            client=client,
            db=db,
            retriever=MagicMock(),
            behavior=BehaviorConfig(typing_min_seconds=0.0, typing_max_seconds=0.0),
            bot_name="Black Cat",
            allowed_channels={555},
            debug_fallback_channel_id=None,
        )
        raw = await harness.execute(
            "send_message",
            {"channel_id": "555", "text": "hi"},
            default_channel_id="555",
        )
        res = json.loads(raw)
        assert res["ok"] is False
        assert "Missing permission" in res["error"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_schedule_followup_accepts_future_datetime_and_rejects_invalid(tmp_path: Path):
    import json
    from datetime import datetime, timedelta, timezone
    from unittest.mock import AsyncMock, MagicMock

    class _AllowedChannel(discord.abc.Messageable):
        def __init__(self, cid: int):
            self.id = cid

        async def _get_channel(self):
            return self

    ch = _AllowedChannel(555)
    client = MagicMock()
    client.user = SimpleNamespace(id=1)
    client.get_channel.return_value = ch
    client.fetch_channel = AsyncMock(return_value=None)

    tz_plus8 = timezone(timedelta(hours=8))
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        harness = ToolHarness(
            client=client,
            db=db,
            retriever=MagicMock(),
            behavior=BehaviorConfig(),
            bot_name="Black Cat",
            allowed_channels={555},
            tz=tz_plus8,
        )

        # Valid local datetime string (naive -> interpreted in harness.tz)
        future_dt = (datetime.now(tz_plus8) + timedelta(hours=2)).replace(second=0, microsecond=0)
        raw_ok = await harness.execute(
            "schedule_followup",
            {
                "channel_id": "555",
                "run_at": future_dt.strftime("%Y-%m-%d %H:%M"),
                "note": "check on exam",
            },
            default_channel_id="555",
        )
        res_ok = json.loads(raw_ok)
        assert res_ok["ok"] is True
        assert res_ok["channel_id"] == "555"
        assert res_ok["followup_id"] > 0

        # Stored due_at matches future_dt timestamp
        due = db.pop_due_followups(now_ts=future_dt.timestamp() + 1)
        assert len(due) == 1
        assert due[0].note == "check on exam"
        assert abs(due[0].due_at - future_dt.timestamp()) < 1.0

        # Past datetime -> error
        past_dt = datetime.now(tz_plus8) - timedelta(minutes=10)
        raw_past = await harness.execute(
            "schedule_followup",
            {
                "channel_id": "555",
                "run_at": past_dt.strftime("%Y-%m-%d %H:%M"),
                "note": "too late",
            },
            default_channel_id="555",
        )
        res_past = json.loads(raw_past)
        assert res_past["ok"] is False
        assert "in the past" in res_past["error"]

        # Beyond 365 days -> error
        too_far_dt = datetime.now(tz_plus8) + timedelta(days=366)
        raw_far = await harness.execute(
            "schedule_followup",
            {
                "channel_id": "555",
                "run_at": too_far_dt.strftime("%Y-%m-%d %H:%M"),
                "note": "next decade",
            },
            default_channel_id="555",
        )
        res_far = json.loads(raw_far)
        assert res_far["ok"] is False
        assert "365 days" in res_far["error"]

        # Invalid format (e.g., date-only or garbage) -> error
        raw_bad = await harness.execute(
            "schedule_followup",
            {
                "channel_id": "555",
                "run_at": "2026-12-30",
                "note": "missing time",
            },
            default_channel_id="555",
        )
        res_bad = json.loads(raw_bad)
        assert res_bad["ok"] is False
        assert "Invalid run_at format" in res_bad["error"]

        # Trailing timezone abbreviation (e.g., UTC) is accepted
        future_utc = (datetime.now(timezone.utc) + timedelta(hours=3)).replace(second=0, microsecond=0)
        raw_tz = await harness.execute(
            "schedule_followup",
            {
                "channel_id": "555",
                "run_at": future_utc.strftime("%Y-%m-%d %H:%M UTC"),
                "note": "utc reminder",
            },
            default_channel_id="555",
        )
        res_tz = json.loads(raw_tz)
        assert res_tz["ok"] is True
        pending_tz = db.get_pending_followups("555")
        assert len(pending_tz) == 1
        assert abs(pending_tz[0].due_at - future_utc.timestamp()) < 1.0
    finally:
        db.close()


@pytest.mark.asyncio
async def test_edit_and_cancel_followup_tools_and_prompt_display(tmp_path: Path):
    from datetime import datetime, timedelta, timezone

    from src.memory.db import MessageRecord
    from src.prompt_builder import build_turn_prompt

    tz_plus8 = timezone(timedelta(hours=8))
    harness, db = _make_harness(tmp_path, allowed_channels={555, 666})
    harness.tz = tz_plus8
    try:
        future_1 = (datetime.now(tz_plus8) + timedelta(hours=2)).replace(second=0, microsecond=0)
        future_2 = (datetime.now(tz_plus8) + timedelta(hours=5)).replace(second=0, microsecond=0)
        f1 = db.schedule_followup(channel_id="555", due_at=future_1.timestamp(), note="check oven")
        f_other = db.schedule_followup(channel_id="666", due_at=future_1.timestamp(), note="private dm note")

        # Prompt includes pending follow-ups for current channel only (not other channels)
        prompt = build_turn_prompt(
            server_name="Test",
            channel_id="555",
            channel_name="general",
            is_dm=False,
            directly_addressed=True,
            seconds_since_last_reply=None,
            accessible_channels=[],
            self_state=db.get_self_state(),
            profiles=[],
            memories=[],
            recent_messages=[
                MessageRecord(
                    id="1",
                    channel_id="555",
                    author_id="u1",
                    author_name="Alice",
                    is_bot=False,
                    content="move that reminder",
                    reply_to_id=None,
                    created_at=1700000000.0,
                )
            ],
            pending_followups=db.get_pending_followups("555"),
            tz=tz_plus8,
        )
        assert "=== YOUR PENDING FOLLOW-UPS HERE ===" in prompt
        assert f"[id={f1}]" in prompt
        assert "check oven" in prompt
        assert "private dm note" not in prompt

        # Edit with neither run_at nor note -> error
        res_empty = json.loads(
            await harness.execute("edit_followup", {"followup_id": f1}, default_channel_id="555")
        )
        assert res_empty["ok"] is False

        # Edit time only -> preserves note
        res_edit_time = json.loads(
            await harness.execute(
                "edit_followup",
                {"followup_id": f1, "run_at": future_2.strftime("%Y-%m-%d %H:%M")},
                default_channel_id="555",
            )
        )
        assert res_edit_time["ok"] is True
        assert res_edit_time["note"] == "check oven"
        assert abs(db.get_pending_followups("555")[0].due_at - future_2.timestamp()) < 1.0

        # Edit note only (also accepts '#id' string format) -> preserves time
        res_edit_note = json.loads(
            await harness.execute(
                "edit_followup",
                {"followup_id": f"#{f1}", "note": "check lasagna"},
                default_channel_id="555",
            )
        )
        assert res_edit_note["ok"] is True
        assert res_edit_note["note"] == "check lasagna"
        assert abs(db.get_pending_followups("555")[0].due_at - future_2.timestamp()) < 1.0

        # Wrong ID / cross-channel ID -> returns autocorrect hint with valid pending IDs
        res_cross = json.loads(
            await harness.execute(
                "cancel_followup",
                {"followup_id": f_other},
                default_channel_id="555",
            )
        )
        assert res_cross["ok"] is False
        assert str(f1) in res_cross["error"]
        assert len(db.get_pending_followups("666")) == 1

        # Cancel valid ID -> succeeds and removes from pending
        res_cancel = json.loads(
            await harness.execute(
                "cancel_followup",
                {"followup_id": f1},
                default_channel_id="555",
            )
        )
        assert res_cancel["ok"] is True
        assert res_cancel["cancelled_followup_id"] == f1
        assert db.get_pending_followups("555") == []

        # Cancelling again -> error
        res_again = json.loads(
            await harness.execute(
                "cancel_followup",
                {"followup_id": f1},
                default_channel_id="555",
            )
        )
        assert res_again["ok"] is False
    finally:
        db.close()


def test_is_directly_addressed_falls_back_to_db_for_uncached_bot_replies(tmp_path: Path, monkeypatch):
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        db.save_message(
            message_id="100",
            channel_id="555",
            author_id="999",
            author_name="Black Cat",
            is_bot=True,
            content="hi there",
            reply_to_id=None,
            created_at=1000.0,
        )
        db.save_message(
            message_id="101",
            channel_id="555",
            author_id="42",
            author_name="Alice",
            is_bot=False,
            content="hello",
            reply_to_id=None,
            created_at=1005.0,
        )
        bot = BlackCatBot.__new__(BlackCatBot)
        bot.db = db
        bot.settings = SimpleNamespace(bot_name="Black Cat")
        monkeypatch.setattr(BlackCatBot, "user", property(lambda self: SimpleNamespace(id=999)))

        # Uncached reply to bot message -> True via SQLite fallback
        msg_reply_bot = SimpleNamespace(
            mentions=[],
            reference=SimpleNamespace(resolved=None, message_id=100),
            content="yeah totally!",
        )
        assert bot._is_directly_addressed(msg_reply_bot) is True

        # Uncached reply to another human -> False
        msg_reply_human = SimpleNamespace(
            mentions=[],
            reference=SimpleNamespace(resolved=None, message_id=101),
            content="agreed",
        )
        assert bot._is_directly_addressed(msg_reply_human) is False

        # Mention of bot name in text -> True
        msg_name = SimpleNamespace(mentions=[], reference=None, content="hey black cat!")
        assert bot._is_directly_addressed(msg_name) is True
    finally:
        db.close()


@pytest.mark.asyncio
async def test_resolve_references_handles_replies_and_discord_links(tmp_path: Path):
    from unittest.mock import AsyncMock

    harness, db = _make_harness(tmp_path, allowed_channels={100, 200})
    try:
        db.save_message(
            message_id="501",
            channel_id="100",
            author_id="u1",
            author_name="Alice",
            is_bot=False,
            content="original thought",
            reply_to_id=None,
            created_at=1000.0,
        )
        db.save_message(
            message_id="601",
            channel_id="200",
            author_id="u2",
            author_name="Bob",
            is_bot=False,
            content="linked announcement",
            reply_to_id=None,
            created_at=1010.0,
        )
        ch200 = MagicMock(spec=discord.TextChannel)
        ch200.id = 200
        ch200.name = "news"
        harness.client.get_channel.return_value = ch200

        bot = BlackCatBot.__new__(BlackCatBot)
        bot.db = db
        bot.harness = harness

        msg = SimpleNamespace(
            channel=SimpleNamespace(id=100, fetch_message=AsyncMock()),
            reference=SimpleNamespace(resolved=None, message_id=501),
            message_snapshots=[],
            content="check this https://discord.com/channels/777/200/601",
        )
        notes = await bot._resolve_references(msg)
        assert any('replying to Alice: "original thought"' in n for n in notes)
        assert any('linked msg in #news by Bob: "linked announcement"' in n for n in notes)
    finally:
        db.close()


@pytest.mark.asyncio
async def test_read_channel_fetches_live_latest_and_merges_image_notes(tmp_path: Path):
    from datetime import datetime, timezone

    harness, db = _make_harness(tmp_path, allowed_channels={12345})
    try:
        # Pre-populate DB with >= limit older messages AND an image note for live msg 6002
        for i in range(1, 5):
            db.save_message(
                message_id=str(5000 + i),
                channel_id="12345",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content=f"old {i}",
                reply_to_id=None,
                created_at=1700000000.0 + i,
            )
        db.save_message(
            message_id="6002",
            channel_id="12345",
            author_id="u1",
            author_name="Alice",
            is_bot=False,
            content="[attached: cat.png] [image description: a sleepy black cat]",
            reply_to_id=None,
            created_at=1700000200.0,
        )

        live_msgs = [
            SimpleNamespace(
                id=6002,
                created_at=datetime(2026, 12, 29, 12, 1, tzinfo=timezone.utc),
                author=SimpleNamespace(id=1, display_name="Alice", bot=False),
                webhook_id=None,
                clean_content="",
                stickers=[],
                attachments=[SimpleNamespace(filename="cat.png")],
                embeds=[],
                jump_url="https://discord.com/channels/777/12345/6002",
            ),
            SimpleNamespace(
                id=6001,
                created_at=datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc),
                author=SimpleNamespace(id=2, display_name="Bob", bot=False),
                webhook_id=None,
                clean_content="brand new live msg",
                stickers=[],
                attachments=[],
                embeds=[],
                jump_url="https://discord.com/channels/777/12345/6001",
            ),
        ]

        history_calls = 0

        async def fake_history(*, limit, before=None):
            nonlocal history_calls
            history_calls += 1
            for item in live_msgs[:limit]:
                yield item

        fake_channel = MagicMock(spec=discord.TextChannel)
        fake_channel.id = 12345
        fake_channel.guild = SimpleNamespace(id=777)
        fake_channel.history = fake_history
        harness.client.get_channel.return_value = fake_channel

        # Latest page (before_id=None) fetches live history & merges saved image description
        raw_live = await harness.execute(
            "read_channel",
            {"channel_id": "12345", "limit": 2},
            default_channel_id="12345",
        )
        data_live = json.loads(raw_live)
        assert data_live["ok"] is True
        assert history_calls == 1
        assert [m["id"] for m in data_live["messages"]] == ["6001", "6002"]
        assert "[image description: a sleepy black cat]" in data_live["messages"][1]["line"]

        # Older page (before_id set) with enough SQLite rows serves from SQLite without live call
        raw_cached = await harness.execute(
            "read_channel",
            {"channel_id": "12345", "limit": 2, "before_message_id": "5004"},
            default_channel_id="12345",
        )
        data_cached = json.loads(raw_cached)
        assert data_cached["ok"] is True
        assert history_calls == 1  # No extra Discord API call
        assert [m["id"] for m in data_cached["messages"]] == ["5002", "5003"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_evaluate_channel_preserves_pending_images_during_cooldown(tmp_path: Path):
    import time
    from unittest.mock import AsyncMock

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        now = time.time()
        db.save_message(
            message_id="1",
            channel_id="555",
            author_id="u1",
            author_name="Alice",
            is_bot=False,
            content="hi",
            reply_to_id=None,
            created_at=now - 5.0,
        )
        db.save_message(
            message_id="2",
            channel_id="555",
            author_id="u2",
            author_name="Bob",
            is_bot=False,
            content="[attached: pic.png]",
            reply_to_id=None,
            created_at=now - 1.0,
        )
        db.update_last_bot_reply_at("555", now - 3.0)

        bot = BlackCatBot.__new__(BlackCatBot)
        bot.db = db
        bot.behavior = BehaviorConfig(channel_cooldown_seconds=25.0)
        bot._pending_direct = {}
        bot._pending_images = {555: [("2", "img_b64")]}
        bot._run_agent_loop = AsyncMock(return_value=True)
        channel = SimpleNamespace(id=555, name="general")

        # Skipped due to cooldown -> pending images must remain buffered
        await bot._evaluate_channel(channel)
        bot._run_agent_loop.assert_not_awaited()
        assert bot._pending_images[555] == [("2", "img_b64")]

        # Follow-up direct mention consumes those preserved images
        bot._pending_direct[555] = True
        await bot._evaluate_channel(channel)
        assert bot._run_agent_loop.await_args.kwargs["pending_images"] == [("2", "img_b64")]
        assert 555 not in bot._pending_images
    finally:
        db.close()


@pytest.mark.asyncio
async def test_prepare_image_b64_composites_transparency_and_extract_visuals(tmp_path: Path):
    import base64
    import io
    from unittest.mock import AsyncMock

    from PIL import Image

    # Create a 40x40 fully transparent RGBA PNG
    buf = io.BytesIO()
    Image.new("RGBA", (40, 40), (0, 0, 0, 0)).save(buf, format="PNG")
    rgba_bytes = buf.getvalue()

    b64 = BlackCatBot._prepare_image_b64(rgba_bytes, max_dim=32)
    with Image.open(io.BytesIO(base64.b64decode(b64))) as out_img:
        assert out_img.size == (32, 32)
        r, g, b = out_img.getpixel((16, 16))
        # Composited onto Discord dark gray (49, 51, 56), not solid black (0, 0, 0)
        assert abs(r - 49) <= 5 and abs(g - 51) <= 5 and abs(b - 56) <= 5

    # Test _extract_visuals: skips oversized attachment, skips Lottie sticker, caches custom emoji
    bot = BlackCatBot.__new__(BlackCatBot)
    bot.behavior = BehaviorConfig(max_images_per_turn=3, max_image_dimension=64, max_image_bytes=50000)
    bot._emoji_cache = {}
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.content = rgba_bytes
    bot._cdn_client = SimpleNamespace(get=AsyncMock(return_value=resp))

    msg = SimpleNamespace(
        attachments=[
            SimpleNamespace(filename="huge.png", content_type="image/png", size=999999, read=AsyncMock()),
            SimpleNamespace(filename="ok.png", content_type="image/png", size=len(rgba_bytes), read=AsyncMock(return_value=rgba_bytes)),
        ],
        stickers=[
            SimpleNamespace(name="anim", format=discord.StickerFormatType.lottie, read=AsyncMock()),
        ],
        content="look <:cat:12345> <:cat:12345>",
    )
    visuals = await bot._extract_visuals(msg)
    assert len(visuals) == 2
    assert "12345" in bot._emoji_cache
    assert bot._cdn_client.get.await_count == 1


@pytest.mark.asyncio
async def test_save_image_note_autocorrect_error_and_search_memory_and_send_message(tmp_path: Path):
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    from src.memory.db import MemoryRecord

    class _NoopTyping:
        async def __aenter__(self):
            return None

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _OkChannel(discord.abc.Messageable):
        def __init__(self, cid: int):
            self.id = cid
            self.guild = SimpleNamespace(id=1, me=object())
            self.sent: list[dict] = []

        async def _get_channel(self):
            return self

        def permissions_for(self, member):
            return SimpleNamespace(send_messages=True, send_messages_in_threads=True)

        def typing(self):
            return _NoopTyping()

        async def send(self, content=None, reference=None):
            self.sent.append({"content": content, "reference": reference})
            return SimpleNamespace(
                id=8800,
                content=content,
                created_at=datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc),
            )

    harness, db = _make_harness(tmp_path, allowed_channels={555})
    try:
        ch = _OkChannel(555)
        harness.client.get_channel.return_value = ch
        harness.behavior = BehaviorConfig(typing_min_seconds=0.0, typing_max_seconds=0.0)
        harness.retriever.recall_by_query = AsyncMock(
            return_value=[
                MemoryRecord(
                    id=1,
                    channel_id="555",
                    user_ids=["u1"],
                    content="Alice likes matcha",
                    importance=7,
                    created_at=1700000000.0,
                    last_accessed=1700000000.0,
                )
            ]
        )

        db.save_message(
            message_id="4001",
            channel_id="555",
            author_id="u1",
            author_name="Alice",
            is_bot=False,
            content="[attached: tea.jpg]",
            reply_to_id=None,
            created_at=100.0,
        )

        # Invalid message_id -> returns autocorrect hint with valid recent IDs
        bad = json.loads(
            await harness.execute(
                "save_image_note",
                {"message_id": "9999", "description": "a cup of tea"},
                default_channel_id="555",
            )
        )
        assert bad["ok"] is False
        assert "4001" in bad["error"]

        # Valid message_id -> succeeds
        good = json.loads(
            await harness.execute(
                "save_image_note",
                {"message_id": "4001", "description": "a cup of matcha"},
                default_channel_id="555",
            )
        )
        assert good["ok"] is True
        assert "[image description: a cup of matcha]" in db.get_message("4001").content

        # search_memory returns formatted results
        search = json.loads(
            await harness.execute("search_memory", {"query": "matcha"}, default_channel_id="555")
        )
        assert search["ok"] is True
        assert search["results"][0]["content"] == "Alice likes matcha"

        # Normal send_message strips reply_to_message_id when targeting the newest message
        sent_res = json.loads(
            await harness.execute(
                "send_message",
                {"channel_id": "555", "text": "x" * 2100, "reply_to_message_id": "4001"},
                default_channel_id="555",
            )
        )
        assert sent_res["ok"] is True
        assert ch.sent[0]["reference"] is None
        assert len(ch.sent[0]["content"]) == 2000
        saved_bot_msg = db.get_message("8800")
        assert saved_bot_msg is not None and saved_bot_msg.is_bot is True
    finally:
        db.close()


@pytest.mark.asyncio
async def test_consolidator_handles_null_json_fields_and_triggers_self_reflection(tmp_path: Path):
    from unittest.mock import AsyncMock

    from src.memory.consolidator import MemoryConsolidator

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        for i in range(6):
            db.save_message(
                message_id=str(7000 + i),
                channel_id="100",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content=f"msg {i}",
                reply_to_id=None,
                created_at=1000.0 + i,
            )
        # One thought inside the batch, one thought after the batch
        t_in = db.save_internal_thought(channel_id="100", thought="in batch", created_at=1002.0)
        t_future = db.save_internal_thought(channel_id="100", thought="future", created_at=2000.0)

        embedder = MagicMock()
        embedder.embed_batch = AsyncMock(return_value=[[1.0, 0.0, 0.0, 0.0]])
        ollama = MagicMock()
        ollama.chat_json = AsyncMock(
            side_effect=[
                # Consolidation response with null/malformed entries mixed in
                {
                    "memories": [
                        None,
                        {"content": None, "importance": None, "user_ids": None},
                        {"content": "Alice likes jazz", "importance": None, "user_ids": ["u1"]},
                    ],
                    "user_updates": [
                        None,
                        {
                            "user_id": "u1",
                            "display_name": "Alice",
                            "new_facts": ["likes jazz", None],
                            "relationship_notes": None,
                            "affinity_delta": None,
                        },
                    ],
                    "mood": "mellow",
                },
                # Self-reflection response triggered by bucket crossing (interval=5, consolidated=6)
                {
                    "traits_and_style": "chill and observant",
                    "interests_and_opinions": "starting to enjoy jazz",
                    "server_vibe": "cozy music hangout",
                    "reason": "picked up jazz vibes from Alice",
                },
            ]
        )

        consolidator = MemoryConsolidator(
            db=db,
            embedder=embedder,
            ollama=ollama,
            behavior=BehaviorConfig(min_messages_to_consolidate=6, self_reflection_interval_messages=5),
            bot_name="Black Cat",
        )
        await consolidator._consolidate_channel("100")

        assert len(db.get_recent_memories(limit=5)) == 1
        assert db.get_user_profiles(["u1"])[0].facts == ["likes jazz"]
        # Future thought was NOT consolidated with the earlier batch
        remaining_thoughts = db.get_unconsolidated_internal_thoughts("100")
        assert [t.id for t in remaining_thoughts] == [t_future]
        assert t_in is not None
        # Self-reflection ran and recorded history
        state = db.get_self_state()
        assert state.traits_and_style == "chill and observant"
        hist = db.conn.execute("SELECT reason FROM self_state_history").fetchall()
        assert [r["reason"] for r in hist] == ["picked up jazz vibes from Alice"]
    finally:
        db.close()


def test_list_accessible_channels_includes_viewable_readonly_channels(tmp_path: Path, monkeypatch):
    harness, db = _make_harness(tmp_path, allowed_channels={100, 200})
    try:
        ch_rw = SimpleNamespace(
            id=100,
            name="general",
            permissions_for=lambda me: SimpleNamespace(view_channel=True, send_messages=True),
        )
        ch_ro = SimpleNamespace(
            id=200,
            name="announcements",
            permissions_for=lambda me: SimpleNamespace(view_channel=True, send_messages=False),
        )
        guild = SimpleNamespace(name="Test", me=object(), text_channels=[ch_rw, ch_ro], forums=[])

        bot = BlackCatBot.__new__(BlackCatBot)
        bot.harness = harness
        bot.allow_all_channels = False
        bot.allowed_channels = {100, 200}
        bot.debug_fallback_channel_id = None
        monkeypatch.setattr(BlackCatBot, "guilds", property(lambda self: [guild]))

        # Without fallback channel: read-only channel is included with [read-only] tag
        listed = bot._list_accessible_channels(exclude_channel_id=999)
        assert ("200", "#announcements [read-only] (Test)") in listed

        # With fallback channel configured: no [read-only] tag
        bot.debug_fallback_channel_id = 9999
        listed_fb = bot._list_accessible_channels(exclude_channel_id=999)
        assert ("200", "#announcements (Test)") in listed_fb
    finally:
        db.close()


@pytest.mark.asyncio
async def test_close_awaits_cancelled_eval_and_debounce_tasks_before_closing_db(tmp_path: Path):
    import asyncio
    from unittest.mock import AsyncMock

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    cancelled_cleaned = False

    async def fake_eval():
        nonlocal cancelled_cleaned
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled_cleaned = True
            raise

    bot = BlackCatBot.__new__(BlackCatBot)
    bot._closing = False
    bot._stop_event = asyncio.Event()
    bot._followup_task = None
    bot._status_task = None
    eval_task = asyncio.create_task(fake_eval())
    await asyncio.sleep(0)
    bot._debounce_tasks = {}
    bot._active_eval_tasks = {eval_task}
    bot.consolidator = SimpleNamespace(stop=AsyncMock())
    bot._cdn_client = SimpleNamespace(aclose=AsyncMock())
    bot.ollama = SimpleNamespace(close=AsyncMock())
    bot.db = db
    # Patch discord.Client.close on instance via super()-free check by monkeypatching base
    orig_close = discord.Client.close
    discord.Client.close = AsyncMock()  # type: ignore[method-assign]
    try:
        await bot.close()
        assert cancelled_cleaned is True
        assert eval_task.done() is True
    finally:
        discord.Client.close = orig_close  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_followup_loop_retries_when_ollama_offline_and_marks_done_on_success(tmp_path: Path):
    import asyncio
    import time
    from unittest.mock import AsyncMock

    harness, db = _make_harness(tmp_path, allowed_channels={555})
    try:
        now = time.time()
        fid = db.schedule_followup(channel_id="555", due_at=now - 5.0, note="check back")
        # Force due_at into the past (schedule_followup clamps >= now+1)
        db.conn.execute("UPDATE scheduled_followups SET due_at = ? WHERE id = ?", (now - 5.0, fid))
        db.conn.commit()

        ch = SimpleNamespace(id=555)
        harness._resolve_allowed_channel = AsyncMock(return_value=ch)

        bot = BlackCatBot.__new__(BlackCatBot)
        bot.db = db
        bot.harness = harness
        bot.behavior = BehaviorConfig(followup_poll_seconds=0.01)
        bot._stop_event = asyncio.Event()
        bot._channel_locks = {}

        calls = 0

        async def fake_loop(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return False  # Ollama offline on first try
            bot._stop_event.set()
            return True

        bot._run_agent_loop = AsyncMock(side_effect=fake_loop)
        await asyncio.wait_for(bot._followup_loop(), timeout=2.0)

        assert calls == 2
        assert db.get_due_followups(now_ts=now + 10.0) == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_seed_channel_history_and_flatten_tool_messages(tmp_path: Path, monkeypatch):
    from datetime import datetime, timezone

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        bot = BlackCatBot.__new__(BlackCatBot)
        bot.db = db
        bot.behavior = BehaviorConfig(working_memory_messages=5)
        bot.settings = SimpleNamespace(bot_name="Black Cat")
        monkeypatch.setattr(BlackCatBot, "user", property(lambda self: SimpleNamespace(id=999)))

        msgs = [
            SimpleNamespace(
                id=202,
                author=SimpleNamespace(id=999, display_name="BC", bot=True),
                webhook_id=None,
                clean_content="bot reply",
                reference=None,
                message_snapshots=[],
                stickers=[],
                attachments=[],
                embeds=[],
                created_at=datetime(2026, 12, 29, 12, 1, tzinfo=timezone.utc),
            ),
            SimpleNamespace(
                id=201,
                author=SimpleNamespace(id=1, display_name="Alice", bot=False),
                webhook_id=None,
                clean_content="hello",
                reference=None,
                message_snapshots=[],
                stickers=[],
                attachments=[],
                embeds=[],
                created_at=datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc),
            ),
        ]

        async def fake_history(*, limit):
            for m in msgs[:limit]:
                yield m

        channel = SimpleNamespace(id=555, history=fake_history)
        await bot._seed_channel_history(channel)

        recent = db.get_recent_messages("555", limit=5)
        assert [m.id for m in recent] == ["201", "202"]
        assert recent[1].is_bot is True
        assert db.get_unconsolidated_messages("555") == []  # Seeded messages marked consolidated

        flat = BlackCatBot._flatten_tool_messages(
            [
                {"role": "system", "content": "sys"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_channel", "arguments": {"channel_id": "555"}}}]},
                {"role": "tool", "tool_name": "read_channel", "content": '{"ok": true}'},
            ]
        )
        assert flat[1]["role"] == "assistant" and "read_channel" in flat[1]["content"]
        assert flat[2]["role"] == "user" and "[Tool result for read_channel]" in flat[2]["content"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_consolidator_and_reflection_ground_discord_only_identity(tmp_path: Path):
    from unittest.mock import AsyncMock

    from src.memory.consolidator import MemoryConsolidator

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        for i in range(6):
            db.save_message(
                message_id=str(9100 + i),
                channel_id="100",
                author_id="u1",
                author_name="Kenny",
                is_bot=False,
                content=f"Monster Hunter Wilds beta chat {i}",
                reply_to_id=None,
                created_at=1700000000.0 + i,
            )

        captured_systems: list[str] = []

        async def fake_chat_json(*, system: str, user: str, schema: dict, temperature: float):
            captured_systems.append(system)
            if "memories" in schema.get("properties", {}):
                return {
                    "memories": [
                        {
                            "content": "Kenny talked about the Monster Hunter Wilds beta test on Jan 7.",
                            "importance": 6,
                            "user_ids": ["u1"],
                        }
                    ],
                    "user_updates": [],
                    "mood": "chill and observant",
                }
            return {
                "traits_and_style": "Casual and observant.",
                "interests_and_opinions": "Enjoys hearing people chat about Monster Hunter Wilds.",
                "server_vibe": "Gaming hangout.",
                "reason": "Updated from Wilds chat.",
            }

        embedder = MagicMock()
        embedder.embed_batch = AsyncMock(return_value=[[1.0, 0.0, 0.0, 0.0]])
        ollama = MagicMock()
        ollama.chat_json = AsyncMock(side_effect=fake_chat_json)

        consolidator = MemoryConsolidator(
            db=db,
            embedder=embedder,
            ollama=ollama,
            behavior=BehaviorConfig(
                min_messages_to_consolidate=6,
                self_reflection_interval_messages=6,
            ),
            bot_name="Black Cat",
        )
        await consolidator._consolidate_channel("100")

        assert len(captured_systems) == 2
        consolidation_sys, reflection_sys = captured_systems
        assert "strictly inside discord chat" in consolidation_sys.lower()
        assert "a person living in" not in consolidation_sys.lower()
        assert "strictly inside discord chat" in reflection_sys.lower()
        assert "not outside activities you do yourself" in reflection_sys.lower()
    finally:
        db.close()


def test_turn_prompt_grounds_chat_only_boundary(tmp_path: Path):
    from src.prompt_builder import build_turn_prompt

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        state = db.get_self_state()
        unsolicited = build_turn_prompt(
            server_name="Hangout",
            channel_id="100",
            channel_name="general",
            is_dm=False,
            directly_addressed=False,
            seconds_since_last_reply=600.0,
            accessible_channels=[],
            self_state=state,
            profiles=[],
            memories=[],
            recent_messages=[],
        )
        direct = build_turn_prompt(
            server_name="Hangout",
            channel_id="100",
            channel_name="general",
            is_dm=False,
            directly_addressed=True,
            seconds_since_last_reply=600.0,
            accessible_channels=[],
            self_state=state,
            profiles=[],
            memories=[],
            recent_messages=[],
        )
        for prompt in (unsolicited, direct):
            lower = prompt.lower()
            assert "chat-only entity" in lower
            assert "you don't play games or do outside activities" in lower
            assert "never claim you play games or have outside-chat plans/activities" in lower
    finally:
        db.close()
