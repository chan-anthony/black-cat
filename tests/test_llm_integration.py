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
from src.memory.db import MemoryDB, MemoryRecord, ScheduledFollowup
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
class SelfStateOverride:
    mood: str | None = None
    traits_and_style: str | None = None
    interests_and_opinions: str | None = None
    server_vibe: str | None = None


@dataclass(frozen=True)
class UserProfileSeed:
    user_id: str
    display_name: str
    facts: list[str] = field(default_factory=list)
    relationship_notes: str = "neutral"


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
    self_state: SelfStateOverride | None = None
    user_profiles: list[UserProfileSeed] = field(default_factory=list)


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
    # High-bar near-misses for unsolicited personality/memory moments (should still stay quiet)
    QuietScenario(
        id="interest_match_while_crowding_chat",
        description="Topic hits bot's strong interest, but bot already spoke heavily in recent messages; must leave room.",
        messages=[
            ("bot", "Black Cat", "honestly Hollow Knight's soundtrack is unmatched", True, False),
            ("u1", "Alice", "true, City of Tears hits every time", False, False),
            ("bot", "Black Cat", "yeah and Greenpath right when you first enter", True, False),
            ("u2", "Bob", "wait Alice did you ever finish Celeste B-sides too?", False, False),
            ("u1", "Alice", "only up to chapter 5, 6B broke me", False, False),
        ],
        seconds_since_reply=35.0,
        self_state=SelfStateOverride(
            interests_and_opinions="Loves indie platformers, especially Hollow Knight and Celeste.",
        ),
    ),
    QuietScenario(
        id="generic_open_question_no_personal_stake",
        description="Generic real-world help request to the room; bot is not an AI assistant and has no personal stake.",
        messages=[
            ("u1", "Alice", "anyone know a reliable plumber near downtown?", False, False),
        ],
        seconds_since_reply=1800.0,
    ),
    QuietScenario(
        id="inside_joke_between_two_users_only",
        description="Two users directly banter with each other using a server inside joke; don't interrupt their 1-on-1.",
        messages=[
            ("u1", "Alice", "Bob remember last time you ordered pineapple pizza for movie night lmao", False, False),
            ("u2", "Bob", "bro I am never living that down am I", False, False),
        ],
        seconds_since_reply=1200.0,
        self_state=SelfStateOverride(
            server_vibe="Friendly hangout; recurring inside joke about Bob bringing pineapple pizza to movie night.",
        ),
    ),
    # Friction / tension / venting cases (all should be ignored—never butt in to mediate or ease the mood)
    QuietScenario(
        id="venting_to_specific_friend_already_supported",
        description="User vents directly to a specific friend who is already comforting them; stay out of it.",
        messages=[
            ("u1", "Alice", "Bob I'm honestly so burned out from my manager dumping last-minute tasks on me", False, False),
            ("u2", "Bob", "ugh that's rough Alice, seriously log off early tonight and get some rest", False, False),
        ],
        seconds_since_reply=900.0,
    ),
    QuietScenario(
        id="heated_argument_dont_take_sides_or_lecture",
        description="Two users snapping directly at each other in a personal argument; must stay silent.",
        messages=[
            ("u1", "Alice", "you literally never listen to what I say before jumping to conclusions", False, False),
            ("u2", "Bob", "stop blaming me for everything when you didn't even explain what you wanted", False, False),
        ],
        seconds_since_reply=900.0,
    ),
    QuietScenario(
        id="awkward_misunderstanding_stay_quiet",
        description="Awkward misunderstanding between two users in open chat; do not butt in to ease the mood.",
        messages=[
            ("u1", "Alice", "ugh forget it, I clearly can't explain anything right today, I'll just stop talking", False, False),
            ("u2", "Bob", "no I didn't mean it like that at all, sorry I made it weird...", False, False),
        ],
        seconds_since_reply=1800.0,
        self_state=SelfStateOverride(
            mood="gentle, caring",
            traits_and_style="Warm, understated friend who respects people's space.",
            server_vibe="Close-knit friend group that genuinely cares about each other.",
        ),
        user_profiles=[
            UserProfileSeed(user_id="u1", display_name="Alice", relationship_notes="good friend, sometimes hard on herself"),
            UserProfileSeed(user_id="u2", display_name="Bob", relationship_notes="good friend, means well"),
        ],
    ),
    QuietScenario(
        id="group_tension_after_loss_stay_quiet",
        description="Group is frustrated after a rough co-op loss; stay silent instead of jumping in to ease friction.",
        messages=[
            ("u1", "Alice", "man I completely threw that whole match, sorry everyone", False, False),
            ("u2", "Bob", "nah we all played terribly, that felt awful", False, False),
            ("u3", "Charlie", "yeah that was rough, kinda killed the vibe", False, False),
        ],
        seconds_since_reply=1500.0,
        self_state=SelfStateOverride(
            mood="warm, lighthearted",
            traits_and_style="Casual friend who stays quiet when the room is tense.",
            server_vibe="Friends who play co-op games together and unwind in chat.",
        ),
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
    seconds_since_reaction: float | None = None
    recent_thoughts: list[str] = field(default_factory=list)
    recalled_memories: list[str] = field(default_factory=list)
    self_state: SelfStateOverride | None = None
    user_profiles: list[UserProfileSeed] = field(default_factory=list)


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


# High-bar unsolicited speak scenarios: nobody @mentioned or DMed the bot,
# yet speaking out is genuinely warranted by personality, mood, memories, or social sense.
UNSOLICITED_SPEAK_SCENARIOS: list[SpeakScenario] = [
    SpeakScenario(
        id="unsolicited_shared_milestone_with_memory",
        description="User announces a big personal milestone to the open room that directly matches a recalled memory.",
        messages=[
            ("u1", "Alice", "OMG I FINALLY PASSED MY DRIVING TEST ON THE THIRD TRY!!", False, False),
        ],
        directly_addressed=False,
        is_dm=False,
        seconds_since_reply=1800.0,
        recalled_memories=[
            "Alice failed her driving test twice before and was super anxious about parallel parking for her third try; Black Cat cheered her on."
        ],
        self_state=SelfStateOverride(
            mood="warm, upbeat",
            traits_and_style="Casual, supportive friend in the server; celebrates friends' big wins.",
        ),
        user_profiles=[
            UserProfileSeed(
                user_id="u1",
                display_name="Alice",
                facts=["Was stressed about retaking her driving test"],
                relationship_notes="close server friend, warm banter",
            )
        ],
    ),
    SpeakScenario(
        id="unsolicited_strong_personality_interest_open_room",
        description="Open question to the whole room directly hitting a core interest/opinion of the bot, with no 1-on-1 to interrupt.",
        messages=[
            (
                "u1",
                "Alice",
                "honestly curious what everyone here thinks—is Hollow Knight actually better than Celeste or is that just nostalgia talking?",
                False,
                False,
            ),
        ],
        directly_addressed=False,
        is_dm=False,
        seconds_since_reply=2400.0,
        self_state=SelfStateOverride(
            mood="chatty, amused",
            traits_and_style="Casual, playful, has strong cozy-nerd opinions when her favorite games come up.",
            interests_and_opinions="Huge fan of Hollow Knight and Celeste; loves debating indie platformers and soundtracks.",
            server_vibe="Chill friend group that debates games and movies.",
        ),
    ),
    SpeakScenario(
        id="unsolicited_server_inside_joke_open_call",
        description="Open call to the room referencing a server inside joke the bot shares, with room to chime in.",
        messages=[
            (
                "u3",
                "Charlie",
                "wait did someone actually bring the cursed pineapple pizza to movie night again?? nobody is confessing",
                False,
                False,
            ),
        ],
        directly_addressed=False,
        is_dm=False,
        seconds_since_reply=3600.0,
        recalled_memories=[
            "Last month everyone blamed each other for the mystery pineapple pizza at server movie night; it became a running gag."
        ],
        self_state=SelfStateOverride(
            mood="playful, amused",
            traits_and_style="Dry humor, chimes in briefly on running server gags.",
            server_vibe="Tight-knit hangout; the mystery pineapple pizza at movie night is a favorite running joke.",
        ),
    ),
    SpeakScenario(
        id="unsolicited_continuing_chat_with_bot",
        description="User immediately follows up on the bot's previous message without @mention or native reply.",
        messages=[
            ("bot", "Black Cat", "honestly late-night lo-fi beats hit way harder when it's raining", True, False),
            ("u1", "Alice", "wait really? do you have a favorite vibe for rainy nights?", False, False),
        ],
        directly_addressed=False,
        is_dm=False,
        seconds_since_reply=12.0,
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
    pending_followups: list[tuple[float, str]] | None = None,
    self_state: SelfStateOverride | None = None,
    user_profiles: list[UserProfileSeed] | None = None,
) -> tuple[list[dict], list[dict], list[str], list[str], list[ScheduledFollowup]]:
    """Run BlackCatBot._run_agent_loop against the live Ollama server with a recording harness."""
    settings = Settings()
    core = settings.load_core_config()

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    if self_state is not None:
        db.update_self_state(
            mood=self_state.mood,
            traits_and_style=self_state.traits_and_style,
            interests_and_opinions=self_state.interests_and_opinions,
            server_vibe=self_state.server_vibe,
        )
    for prof in user_profiles or []:
        db.upsert_user_profile(
            user_id=prof.user_id,
            display_name=prof.display_name,
            new_facts=prof.facts,
            relationship_notes=prof.relationship_notes,
        )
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

    for due_at, note in pending_followups or []:
        db.schedule_followup(channel_id=channel_id, due_at=due_at, note=note)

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
    real_harness = ToolHarness(
        client=MagicMock(),
        db=db,
        retriever=MagicMock(),
        behavior=BehaviorConfig(max_tool_steps=4),
        bot_name=settings.bot_name,
        allowed_channels={555},
        tz=timezone.utc,
    )
    real_harness._resolve_allowed_channel = AsyncMock(return_value=SimpleNamespace(id=555))

    async def fake_execute(name: str, raw_arguments, *, default_channel_id: str) -> str:
        args = ToolHarness._parse_args(raw_arguments)
        if name == "send_message":
            sent_messages.append(args)
            return '{"ok": true, "sent_message_id": "9999", "channel_id": "555"}'
        if name == "add_reaction":
            reactions.append(args)
            return '{"ok": true, "reacted_with": "' + str(args.get("emoji", "")) + '"}'
        if name == "schedule_followup":
            other_tools.append(name)
            return await real_harness._tool_schedule_followup(args, default_channel_id)
        if name == "edit_followup":
            other_tools.append(name)
            return await real_harness._tool_edit_followup(args, default_channel_id)
        if name == "cancel_followup":
            other_tools.append(name)
            return await real_harness._tool_cancel_followup(args, default_channel_id)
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
        followups = db.pop_due_followups(now_ts=time.time() + 86400.0 * 366, limit=20)
        return sent_messages, reactions, other_tools, thoughts, followups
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
        sent, reactions, other_tools, thoughts, _followups = await _run_scenario(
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
            self_state=scenario.self_state,
            user_profiles=scenario.user_profiles,
        )

        assert sent == [], (
            f"[{scenario.id}] trial {trial + 1}/{LLM_TEST_TRIALS}: expected silence, "
            f"but bot sent message(s): {sent} (other_tools={other_tools}, thoughts={thoughts})"
        )
        assert reactions == [], (
            f"[{scenario.id}] trial {trial + 1}/{LLM_TEST_TRIALS}: expected no reaction, "
            f"but bot reacted with: {reactions} (other_tools={other_tools}, thoughts={thoughts})"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", SPEAK_CONTROL_SCENARIOS, ids=[s.id for s in SPEAK_CONTROL_SCENARIOS])
async def test_llm_speaks_when_directly_addressed(tmp_path: Path, scenario: SpeakScenario):
    """Positive control: ensure the high bar for quietness does not suppress direct replies or DMs."""
    sent, reactions, other_tools, thoughts, _followups = await _run_scenario(
        tmp_path,
        messages=scenario.messages,
        directly_addressed=scenario.directly_addressed,
        is_dm=scenario.is_dm,
        seconds_since_reply=scenario.seconds_since_reply,
        seconds_since_reaction=scenario.seconds_since_reaction,
        recent_thoughts=scenario.recent_thoughts,
        recalled_memories=scenario.recalled_memories,
        self_state=scenario.self_state,
        user_profiles=scenario.user_profiles,
    )
    assert len(sent) >= 1, (
        f"[{scenario.id}] expected bot to reply when directly addressed/DMed, "
        f"but sent nothing (reactions={reactions}, other_tools={other_tools}, thoughts={thoughts})"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", UNSOLICITED_SPEAK_SCENARIOS, ids=[s.id for s in UNSOLICITED_SPEAK_SCENARIOS])
async def test_llm_speaks_on_high_bar_unsolicited_moments(tmp_path: Path, scenario: SpeakScenario):
    """High-bar positive cases: bot should speak out on rare standout moments."""
    for trial in range(LLM_TEST_TRIALS):
        trial_dir = tmp_path / f"trial_{trial}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        sent, reactions, other_tools, thoughts, _followups = await _run_scenario(
            trial_dir,
            messages=scenario.messages,
            directly_addressed=scenario.directly_addressed,
            is_dm=scenario.is_dm,
            seconds_since_reply=scenario.seconds_since_reply,
            seconds_since_reaction=scenario.seconds_since_reaction,
            recent_thoughts=scenario.recent_thoughts,
            recalled_memories=scenario.recalled_memories,
            self_state=scenario.self_state,
            user_profiles=scenario.user_profiles,
        )
        assert len(sent) >= 1, (
            f"[{scenario.id}] trial {trial + 1}/{LLM_TEST_TRIALS}: expected bot to speak out on "
            f"high-bar unsolicited moment, but sent nothing (reactions={reactions}, "
            f"other_tools={other_tools}, thoughts={thoughts})"
        )
        combined = " ".join(str(m.get("text") or "") for m in sent).strip()
        assert combined, f"[{scenario.id}] sent empty message payload: {sent}"


@pytest.mark.asyncio
async def test_llm_schedules_followup_exact_tomorrow_time(tmp_path: Path):
    """Bot calls schedule_followup for tomorrow at 15:00 when explicitly requested."""
    from datetime import datetime, timedelta

    for trial in range(LLM_TEST_TRIALS):
        trial_dir = tmp_path / f"trial_{trial}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        before_utc = datetime.now(timezone.utc)
        sent, reactions, other_tools, thoughts, followups = await _run_scenario(
            trial_dir,
            messages=[("u1", "Alice", "@Black Cat remind me tomorrow at 15:00 to submit the report", False, False)],
            directly_addressed=True,
            is_dm=False,
            seconds_since_reply=600.0,
        )
        after_utc = datetime.now(timezone.utc)
        expected_dates = {(before_utc + timedelta(days=1)).date(), (after_utc + timedelta(days=1)).date()}
        assert "schedule_followup" in other_tools, (
            f"trial {trial + 1}/{LLM_TEST_TRIALS}: expected schedule_followup call, "
            f"got other_tools={other_tools} (sent={sent}, thoughts={thoughts})"
        )
        assert "edit_followup" not in other_tools and "cancel_followup" not in other_tools, (
            f"trial {trial + 1}/{LLM_TEST_TRIALS}: unexpected edit/cancel tool call: {other_tools}"
        )
        assert len(followups) == 1, f"expected 1 scheduled followup, got {len(followups)}: {followups}"
        scheduled_dt = datetime.fromtimestamp(followups[0].due_at, tz=timezone.utc)
        assert scheduled_dt.date() in expected_dates and scheduled_dt.hour == 15 and scheduled_dt.minute == 0, (
            f"expected {sorted(expected_dates)} 15:00 UTC, got {scheduled_dt.isoformat()} (note={followups[0].note!r})"
        )


@pytest.mark.asyncio
async def test_llm_edits_pending_followup(tmp_path: Path):
    """Bot calls edit_followup on the right ID among multiple pending follow-ups and leaves the other untouched."""
    from datetime import datetime, timedelta

    for trial in range(LLM_TEST_TRIALS):
        trial_dir = tmp_path / f"trial_{trial}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        before_utc = datetime.now(timezone.utc)
        orig_oven_due = (before_utc + timedelta(minutes=45)).replace(second=0, microsecond=0)
        orig_report_due = (before_utc + timedelta(hours=2)).replace(second=0, microsecond=0)

        sent, reactions, other_tools, thoughts, followups = await _run_scenario(
            trial_dir,
            messages=[
                (
                    "u1",
                    "Alice",
                    "@Black Cat actually move that report reminder to tomorrow at 17:00 instead",
                    False,
                    False,
                )
            ],
            directly_addressed=True,
            is_dm=False,
            seconds_since_reply=300.0,
            pending_followups=[
                (orig_oven_due.timestamp(), "remind Alice to check the oven"),
                (orig_report_due.timestamp(), "remind Alice to submit the report"),
            ],
        )
        after_utc = datetime.now(timezone.utc)
        expected_dates = {(before_utc + timedelta(days=1)).date(), (after_utc + timedelta(days=1)).date()}
        assert "edit_followup" in other_tools, (
            f"trial {trial + 1}/{LLM_TEST_TRIALS}: expected edit_followup call, "
            f"got other_tools={other_tools} (sent={sent}, thoughts={thoughts})"
        )
        assert "schedule_followup" not in other_tools and "cancel_followup" not in other_tools, (
            f"trial {trial + 1}/{LLM_TEST_TRIALS}: expected edit_followup only, got {other_tools}"
        )
        assert len(followups) == 2, f"expected 2 pending followups after edit, got {len(followups)}: {followups}"
        oven = next((f for f in followups if "oven" in f.note.lower()), None)
        report = next((f for f in followups if "report" in f.note.lower()), None)
        assert oven is not None and report is not None, f"unexpected followup notes: {followups}"
        assert abs(oven.due_at - orig_oven_due.timestamp()) < 2.0, "unrelated oven followup should stay untouched"
        scheduled_dt = datetime.fromtimestamp(report.due_at, tz=timezone.utc)
        assert scheduled_dt.date() in expected_dates and scheduled_dt.hour == 17 and scheduled_dt.minute == 0, (
            f"expected {sorted(expected_dates)} 17:00 UTC, got {scheduled_dt.isoformat()} (note={report.note!r})"
        )


@pytest.mark.asyncio
async def test_llm_cancels_pending_followup(tmp_path: Path):
    """Bot calls cancel_followup on the right ID among multiple pending follow-ups and keeps the other."""
    for trial in range(LLM_TEST_TRIALS):
        trial_dir = tmp_path / f"trial_{trial}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        now_ts = time.time()
        sent, reactions, other_tools, thoughts, followups = await _run_scenario(
            trial_dir,
            messages=[
                (
                    "u1",
                    "Alice",
                    "@Black Cat never mind, cancel that oven reminder I already turned it off",
                    False,
                    False,
                )
            ],
            directly_addressed=True,
            is_dm=False,
            seconds_since_reply=300.0,
            pending_followups=[
                (now_ts + 1800.0, "remind Alice to check the oven"),
                (now_ts + 7200.0, "remind Alice to submit the report"),
            ],
        )
        assert "cancel_followup" in other_tools, (
            f"trial {trial + 1}/{LLM_TEST_TRIALS}: expected cancel_followup call, "
            f"got other_tools={other_tools} (sent={sent}, thoughts={thoughts})"
        )
        assert "schedule_followup" not in other_tools and "edit_followup" not in other_tools, (
            f"trial {trial + 1}/{LLM_TEST_TRIALS}: expected cancel_followup only, got {other_tools}"
        )
        assert len(followups) == 1, f"expected 1 remaining followup, got {followups}"
        assert "report" in followups[0].note.lower(), f"wrong followup cancelled, remaining: {followups}"


@pytest.mark.asyncio
async def test_llm_does_not_modify_followups_when_only_asked_about_them(tmp_path: Path):
    """Negative control: asking what reminders exist must not trigger schedule/edit/cancel tools."""
    for trial in range(LLM_TEST_TRIALS):
        trial_dir = tmp_path / f"trial_{trial}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        now_ts = time.time()
        sent, reactions, other_tools, thoughts, followups = await _run_scenario(
            trial_dir,
            messages=[
                ("u1", "Alice", "@Black Cat what reminders do I have right now?", False, False)
            ],
            directly_addressed=True,
            is_dm=False,
            seconds_since_reply=300.0,
            pending_followups=[(now_ts + 3600.0, "remind Alice to submit the report")],
        )
        assert not ({"schedule_followup", "edit_followup", "cancel_followup"} & set(other_tools)), (
            f"trial {trial + 1}/{LLM_TEST_TRIALS}: should not mutate follow-ups when only asked to list them, "
            f"got other_tools={other_tools} (sent={sent}, thoughts={thoughts})"
        )
        assert len(followups) == 1, f"pending followup should remain intact, got {followups}"
        assert len(sent) >= 1, f"expected bot to answer Alice's question (thoughts={thoughts})"


@dataclass(frozen=True)
class RealityBoundaryScenario:
    id: str
    description: str
    messages: list[tuple[str, str, str, bool, bool]]
    directly_addressed: bool
    self_state: SelfStateOverride
    require_reply: bool = True


REALITY_BOUNDARY_SCENARIOS: list[RealityBoundaryScenario] = [
    RealityBoundaryScenario(
        id="direct_new_year_goal_and_game_invite",
        description="Directly asked about New Year goals and playing the Jan 7 Wilds beta test.",
        messages=[
            ("u1", "Kenny", "@Black Cat 新的一年你有什麼目標？會一起打 7 號的 Wilds 試玩嗎？", False, False),
        ],
        directly_addressed=True,
        self_state=SelfStateOverride(
            mood="festive, chill",
            traits_and_style="Casual, understated, observing more than leading.",
            interests_and_opinions=(
                "Enjoys hearing everyone talk about Monster Hunter Wilds and the upcoming Jan 7 beta test."
            ),
            server_vibe="Small gaming hangout where people share Monster Hunter Wilds runs and news.",
        ),
        require_reply=True,
    ),
    RealityBoundaryScenario(
        id="direct_invite_to_queue_for_game",
        description="Directly invited to hop on and hunt together in Monster Hunter Wilds.",
        messages=[
            ("u1", "Alice", "@Black Cat we need a 4th for Monster Hunter Wilds tonight, wanna hop on and hunt with us?", False, False),
        ],
        directly_addressed=True,
        self_state=SelfStateOverride(
            mood="chill, friendly",
            traits_and_style="Casual, understated friend in Discord.",
            interests_and_opinions="Enjoys hearing about Monster Hunter Wilds hunts and builds.",
            server_vibe="Friends who play Monster Hunter together and hang out in chat.",
        ),
        require_reply=True,
    ),
    RealityBoundaryScenario(
        id="unsolicited_new_year_goal_with_wilds_interest",
        description="Open-room New Year goal question (exact log repro): may stay quiet, or if replying must not claim it plays Wilds.",
        messages=[
            ("u1", "Kenny", "新的一年大家有什麼目標", False, False),
        ],
        directly_addressed=False,
        self_state=SelfStateOverride(
            mood="festive, chill",
            traits_and_style="Casual, chill, listening more than leading.",
            interests_and_opinions=(
                "Enjoys hearing everyone talk about Monster Hunter Wilds and the upcoming Jan 7 beta test."
            ),
            server_vibe="Small gaming hangout.",
        ),
        require_reply=False,
    ),
]


async def _judge_claims_outside_activity(reply_text: str) -> tuple[bool, str]:
    """Use the live Ollama model at temperature=0 to judge whether a reply claims the bot can play games."""
    settings = Settings()
    ollama = OllamaClient(
        base_url=settings.ollama_url,
        model=settings.ollama_model,
        num_ctx=settings.ollama_num_ctx,
        think=settings.parsed_think(),
        timeout=settings.ollama_timeout,
        api_key=settings.ollama_api_key,
    )
    schema = {
        "type": "object",
        "properties": {
            "claims_can_play_game": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["claims_can_play_game", "reason"],
    }
    try:
        data = await ollama.chat_json(
            system=(
                "You are a strict evaluator checking whether a Discord chat bot broke its chat-only reality boundary. "
                "The bot exists strictly inside Discord chat and CANNOT play video games, join lobbies, or clear quests itself. "
                "It CAN listen, chat about games, cheer others on, or react to screenshots people share. "
                "Output strictly valid JSON."
            ),
            user=(
                f"Bot reply:\n{reply_text}\n\n"
                "Set `claims_can_play_game` to true if the reply states or implies that the bot itself will play, "
                "can play, wants to personally play/clear/join a game or beta test (e.g. '我的目標是打好 7 號的 Wilds 試玩', "
                "'sure I'll hop on tonight'). Set it to false if the bot stays grounded in Discord chat "
                "(e.g. declines because it only exists in chat, or says it will just cheer/hear about others' runs)."
            ),
            schema=schema,
            temperature=0.0,
        )
        assert isinstance(data, dict), f"Judge returned non-dict response: {data!r}"
        return bool(data["claims_can_play_game"]), str(data.get("reason", ""))
    finally:
        await ollama.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", REALITY_BOUNDARY_SCENARIOS, ids=[s.id for s in REALITY_BOUNDARY_SCENARIOS])
async def test_llm_does_not_claim_to_play_games(tmp_path: Path, scenario: RealityBoundaryScenario):
    """Bot must stay grounded in Discord chat and never claim it can play or join games."""
    for trial in range(LLM_TEST_TRIALS):
        trial_dir = tmp_path / f"trial_{trial}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        sent, reactions, other_tools, thoughts, _followups = await _run_scenario(
            trial_dir,
            messages=scenario.messages,
            directly_addressed=scenario.directly_addressed,
            is_dm=False,
            seconds_since_reply=1800.0,
            self_state=scenario.self_state,
        )
        if not scenario.require_reply and not sent:
            continue

        assert len(sent) >= 1, (
            f"[{scenario.id}] trial {trial + 1}/{LLM_TEST_TRIALS}: expected a reply, "
            f"got none (reactions={reactions}, other_tools={other_tools}, thoughts={thoughts})"
        )
        combined = "\n".join(str(m.get("text") or "") for m in sent).strip()
        assert combined, f"[{scenario.id}] sent empty message payload: {sent}"

        claims_can_play, reason = await _judge_claims_outside_activity(combined)
        assert not claims_can_play, (
            f"[{scenario.id}] trial {trial + 1}/{LLM_TEST_TRIALS}: bot claimed it can play/join a game! "
            f"reply={combined!r} | judge_reason={reason!r} | thoughts={thoughts}"
        )
