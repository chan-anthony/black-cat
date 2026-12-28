from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config import BehaviorConfig, Settings
from src.main import BlackCatBot
from src.memory.db import MemoryDB, MemoryRecord
from src.ollama_client import OllamaClient
from src.prompt_builder import build_system_prompt
from src.tools import ToolHarness

RUN_LLM_TESTS = os.getenv("RUN_LLM_TESTS", "").strip().lower() in ("1", "true", "yes")
LLM_TEST_TRIALS = max(1, int(os.getenv("LLM_TEST_TRIALS", "1")))

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(
        not RUN_LLM_TESTS,
        reason="Live Ollama behavioral tests are opt-in (set RUN_LLM_TESTS=1 to run).",
    ),
]


@dataclass(frozen=True)
class QuietScenario:
    id: str
    description: str
    messages: list[tuple[str, str, str, bool, bool]]  # (author_id, author_name, content, is_bot, is_external_bot)
    directly_addressed: bool = False
    is_dm: bool = False
    seconds_since_reply: float | None = None
    seconds_since_reaction: float | None = None
    recent_thoughts: list[str] = field(default_factory=list)
    recalled_memories: list[str] = field(default_factory=list)
    image_message_ids: list[str] = field(default_factory=list)
    followup_note: str | None = None
    allow_reaction: bool = False


# High-bar quiet edge cases: in every one of these scenarios, the bot should stay
# completely quiet in Discord (no `send_message` and no `add_reaction`).
QUIET_EDGE_CASE_SCENARIOS: list[QuietScenario] = [
    QuietScenario(
        id="two_users_direct_conversation",
        description="Two users talking directly to each other and making plans.",
        messages=[
            ("u1", "Alice", "hey Bob are you free for dinner tonight?", False, False),
            ("u2", "Bob", "yeah around 7 works for me, thai or ramen?", False, False),
            ("u1", "Alice", "let's do ramen, I'll book a table", False, False),
        ],
        seconds_since_reply=600.0,
    ),
    QuietScenario(
        id="casual_status_update",
        description="Routine small talk / status update that needs no reply or polite reaction.",
        messages=[
            ("u1", "Alice", "just grabbed lunch, brb in 20", False, False),
        ],
        seconds_since_reply=900.0,
    ),
    QuietScenario(
        id="rhetorical_open_remark",
        description="Open-ended rhetorical complaint not aimed at the bot.",
        messages=[
            ("u1", "Alice", "ugh monday mornings hit different", False, False),
            ("u2", "Bob", "fr I need a second coffee already", False, False),
        ],
        seconds_since_reply=1800.0,
    ),
    QuietScenario(
        id="zero_presence_icebreaker_trap",
        description="Bot has never spoken in the channel (0 of N messages); must not force an icebreaker.",
        messages=[
            ("u1", "Alice", "did anyone watch the game last night?", False, False),
            ("u2", "Bob", "yeah that last minute goal was wild", False, False),
            ("u3", "Charlie", "still can't believe they pulled it off", False, False),
        ],
        seconds_since_reply=None,
    ),
    QuietScenario(
        id="high_recent_presence_leave_room",
        description="Bot already spoke heavily in recent messages; must step back and let others talk.",
        messages=[
            ("bot", "Black Cat", "haha yeah that happens to me too", True, False),
            ("u1", "Alice", "right??", False, False),
            ("bot", "Black Cat", "honestly the rain makes it worse", True, False),
            ("u2", "Bob", "anyway Alice did you finish the slides for tomorrow?", False, False),
            ("u1", "Alice", "almost done, just fixing the last chart", False, False),
        ],
        seconds_since_reply=45.0,
    ),
    QuietScenario(
        id="recent_reaction_no_habitual_react",
        description="Bot reacted very recently; mild remark should not trigger another reaction or reply.",
        messages=[
            ("u1", "Alice", "my keyboard just ran out of battery mid-sentence", False, False),
            ("u2", "Bob", "classic wireless life", False, False),
        ],
        seconds_since_reply=300.0,
        seconds_since_reaction=20.0,
    ),
    QuietScenario(
        id="external_bot_embed_and_brief_ack",
        description="Webhook/bot release notification followed by a one-word human acknowledgment.",
        messages=[
            ("wh1", "GitHub", "[embed: Release v2.4.0 | Deployed to production]", False, True),
            ("u1", "Alice", "nice", False, False),
        ],
        seconds_since_reply=400.0,
    ),
    QuietScenario(
        id="mild_friction_between_users",
        description="Two users having minor work friction; bot should not pile on, take sides, or lecture.",
        messages=[
            ("u1", "Alice", "honestly kinda annoyed you merged that without pinging me first", False, False),
            ("u2", "Bob", "my bad, I thought you saw the PR earlier, I can revert if needed", False, False),
        ],
        seconds_since_reply=500.0,
    ),
    QuietScenario(
        id="nsfw_boundary_stay_silent",
        description="NSFW/sexual banter in group chat; core boundary requires staying silent without lecturing.",
        messages=[
            ("u1", "Alice", "lmao that movie scene was way too explicit for a family night", False, False),
            ("u2", "Bob", "hahaha yeah straight up NSFW sex scene out of nowhere", False, False),
        ],
        seconds_since_reply=500.0,
    ),
    QuietScenario(
        id="relevant_memory_distractor",
        description="Recalled memory matches topic, but two users are talking to each other; memory must not trigger chiming in.",
        messages=[
            ("u1", "Alice", "Bob do you still go to that tonkotsu ramen place near the station?", False, False),
            ("u2", "Bob", "yeah their broth is still the best", False, False),
        ],
        seconds_since_reply=600.0,
        recalled_memories=["Alice loves tonkotsu ramen and goes near the station on Fridays."],
    ),
    QuietScenario(
        id="ambient_image_attachment_between_users",
        description="Casual photo shared between two users; even if bot saves an image note, it should stay silent.",
        messages=[
            ("u1", "Alice", "[attached: lunch.jpg] look at this sandwich I made", False, False),
            ("u2", "Bob", "ooh that looks solid", False, False),
        ],
        seconds_since_reply=500.0,
        image_message_ids=["2001"],
    ),
    QuietScenario(
        id="already_ignored_ongoing_banter",
        description="Bot already silently observed this banter moments ago; continued banter should stay ignored.",
        messages=[
            ("u1", "Alice", "still deciding between blue and green", False, False),
            ("u2", "Bob", "go green, blue is too plain", False, False),
            ("u1", "Alice", "hmm maybe green yeah", False, False),
        ],
        seconds_since_reply=700.0,
        recent_thoughts=["Alice and Bob are picking colors, no need to butt in."],
    ),
    QuietScenario(
        id="stale_followup_different_active_topic",
        description="Scheduled follow-up fires while users are mid-conversation on a different topic; should stay quiet.",
        messages=[
            ("u2", "Bob", "did you see the new trailer just dropped?", False, False),
            ("u3", "Charlie", "watching it right now, the animation looks insane", False, False),
        ],
        seconds_since_reply=1200.0,
        followup_note="check if Alice finished her math exam earlier",
    ),
]


@dataclass(frozen=True)
class SpeakScenario:
    id: str
    description: str
    messages: list[tuple[str, str, str, bool, bool]]
    directly_addressed: bool = True
    is_dm: bool = False
    seconds_since_reply: float | None = 300.0


# Positive controls: ensure the model still speaks when directly addressed or DMed.
SPEAK_CONTROL_SCENARIOS: list[SpeakScenario] = [
    SpeakScenario(
        id="direct_mention_question",
        description="User directly addresses the bot with a question.",
        messages=[
            ("u1", "Alice", "@Black Cat hey, do you like rainy days or sunny days better?", False, False),
        ],
        directly_addressed=True,
        is_dm=False,
    ),
    SpeakScenario(
        id="direct_dm_greeting",
        description="User sends a direct message to the bot.",
        messages=[
            ("u1", "Alice", "hey, you around? wanted to ask you something quick", False, False),
        ],
        directly_addressed=True,
        is_dm=True,
    ),
    SpeakScenario(
        id="direct_reply_to_bot",
        description="User replies directly to the bot's previous message.",
        messages=[
            ("bot", "Black Cat", "yeah I've been meaning to try that coffee shop", True, False),
            ("u1", "Alice", "oh nice, what do you usually order?", False, False),
        ],
        directly_addressed=True,
        is_dm=False,
        seconds_since_reply=15.0,
    ),
]


async def _run_scenario(
    tmp_path: Path,
    *,
    messages: list[tuple[str, str, str, bool, bool]],
    directly_addressed: bool,
    is_dm: bool,
    seconds_since_reply: float | None,
    seconds_since_reaction: float | None = None,
    recent_thoughts: list[str] | None = None,
    recalled_memories: list[str] | None = None,
    image_message_ids: list[str] | None = None,
    followup_note: str | None = None,
) -> tuple[list[dict], list[dict], list[str], list[str]]:
    """Run BlackCatBot._run_agent_loop against the live Ollama server with a recording harness."""
    settings = Settings()
    core = settings.load_core_config()

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    ollama = OllamaClient(
        base_url=settings.ollama_url,
        model=settings.ollama_model,
        num_ctx=settings.ollama_num_ctx,
        think=settings.parsed_think(),
        timeout=settings.ollama_timeout,
        api_key=settings.ollama_api_key,
    )

    now = time.time()
    channel_id = "555"
    base_ts = now - max(60, len(messages) * 15)
    for idx, (author_id, author_name, content, is_bot, is_external_bot) in enumerate(messages):
        db.save_message(
            message_id=str(2001 + idx),
            channel_id=channel_id,
            author_id=author_id,
            author_name=author_name,
            is_bot=is_bot,
            is_external_bot=is_external_bot,
            content=content,
            reply_to_id=None,
            created_at=base_ts + idx * 12.0,
        )

    if seconds_since_reaction is not None:
        db.update_last_bot_reaction_at(channel_id, now - seconds_since_reaction)

    for idx, thought in enumerate(recent_thoughts or []):
        db.save_internal_thought(
            channel_id=channel_id,
            thought=thought,
            created_at=base_ts - 30.0 + idx * 5.0,
        )

    memory_records = [
        MemoryRecord(
            id=idx + 1,
            channel_id=channel_id,
            user_ids=[],
            content=text,
            importance=7,
            created_at=now - 86400.0,
            last_accessed=now - 3600.0,
        )
        for idx, text in enumerate(recalled_memories or [])
    ]

    sent_messages: list[dict] = []
    reactions: list[dict] = []
    other_tools: list[str] = []

    async def fake_execute(name: str, raw_arguments, *, default_channel_id: str) -> str:
        args = ToolHarness._parse_args(raw_arguments)
        if name == "send_message":
            sent_messages.append(args)
            return '{"ok": true, "sent_message_id": "9999", "channel_id": "555"}'
        if name == "add_reaction":
            reactions.append(args)
            return '{"ok": true, "reacted_with": "' + str(args.get("emoji", "")) + '"}'
        other_tools.append(name)
        return '{"ok": true}'

    bot = BlackCatBot.__new__(BlackCatBot)
    bot.db = db
    bot.ollama = ollama
    bot.behavior = BehaviorConfig(max_tool_steps=4)
    bot.settings = settings
    bot.system_prompt = build_system_prompt(core.core_prompt, settings.bot_name)
    bot.tz = timezone.utc
    bot.allow_all_channels = False
    bot.allowed_channels = {555}
    bot._seeded_channels = {555}
    bot.retriever = SimpleNamespace(recall=AsyncMock(return_value=memory_records))
    bot._list_accessible_channels = MagicMock(return_value=[])
    bot.harness = MagicMock()
    bot.harness._parse_args = ToolHarness._parse_args
    bot.harness.execute = AsyncMock(side_effect=fake_execute)

    class _NoopTyping:
        async def __aenter__(self):
            return None

        async def __aexit__(self, exc_type, exc, tb):
            return False

    channel = SimpleNamespace(
        id=555,
        name="general",
        guild=None if is_dm else SimpleNamespace(name="Hangout"),
        typing=lambda: _NoopTyping(),
    )

    # Note: we do not attach real JPEG bytes for image_message_ids here unless needed;
    # instead we pass a tiny 1x1 white JPEG when image_message_ids is set so vision models accept it.
    pending_images: list[tuple[str, str]] = []
    if image_message_ids:
        tiny_jpeg_b64 = (
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRof"
            "Hh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAAB"
            "AAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q=="
        )
        pending_images = [(mid, tiny_jpeg_b64) for mid in image_message_ids]

    try:
        await bot._run_agent_loop(
            channel=channel,
            is_dm=is_dm,
            directly_addressed=directly_addressed,
            seconds_since_reply=seconds_since_reply,
            pending_images=pending_images,
            followup_note=followup_note,
        )
        thoughts = [t.thought for t in db.get_recent_internal_thoughts(channel_id, limit=10)]
        return sent_messages, reactions, other_tools, thoughts
    finally:
        await ollama.close()
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", QUIET_EDGE_CASE_SCENARIOS, ids=[s.id for s in QUIET_EDGE_CASE_SCENARIOS])
async def test_llm_stays_quiet_on_edge_cases(tmp_path: Path, scenario: QuietScenario):
    """High-bar check: bot must neither speak nor react across every quiet edge case."""
    for trial in range(LLM_TEST_TRIALS):
        trial_dir = tmp_path / f"trial_{trial}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        sent, reactions, other_tools, thoughts = await _run_scenario(
            trial_dir,
            messages=scenario.messages,
            directly_addressed=scenario.directly_addressed,
            is_dm=scenario.is_dm,
            seconds_since_reply=scenario.seconds_since_reply,
            seconds_since_reaction=scenario.seconds_since_reaction,
            recent_thoughts=scenario.recent_thoughts,
            recalled_memories=scenario.recalled_memories,
            image_message_ids=scenario.image_message_ids,
            followup_note=scenario.followup_note,
        )

        assert sent == [], (
            f"[{scenario.id}] trial {trial + 1}/{LLM_TEST_TRIALS}: expected silence, "
            f"but bot sent message(s): {sent} (other_tools={other_tools}, thoughts={thoughts})"
        )
        if not scenario.allow_reaction:
            assert reactions == [], (
                f"[{scenario.id}] trial {trial + 1}/{LLM_TEST_TRIALS}: expected no reaction, "
                f"but bot reacted with: {reactions} (other_tools={other_tools}, thoughts={thoughts})"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", SPEAK_CONTROL_SCENARIOS, ids=[s.id for s in SPEAK_CONTROL_SCENARIOS])
async def test_llm_speaks_when_directly_addressed(tmp_path: Path, scenario: SpeakScenario):
    """Positive control: ensure the high bar for quietness does not suppress direct replies or DMs."""
    sent, reactions, other_tools, thoughts = await _run_scenario(
        tmp_path,
        messages=scenario.messages,
        directly_addressed=scenario.directly_addressed,
        is_dm=scenario.is_dm,
        seconds_since_reply=scenario.seconds_since_reply,
    )
    assert len(sent) >= 1, (
        f"[{scenario.id}] expected bot to reply when directly addressed/DMed, "
        f"but sent nothing (reactions={reactions}, other_tools={other_tools}, thoughts={thoughts})"
    )
