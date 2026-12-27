from __future__ import annotations

from datetime import datetime, timezone, tzinfo

from .memory.db import MemoryRecord, MessageRecord, SelfState, UserProfile


def build_system_prompt(core_prompt_template: str, bot_name: str) -> str:
    """Build the immutable bare-bones system prompt (kept static for Ollama KV cache reuse)."""
    return core_prompt_template.format(bot_name=bot_name).strip()


def build_turn_prompt(
    *,
    server_name: str,
    channel_id: str,
    channel_name: str,
    is_dm: bool,
    directly_addressed: bool,
    seconds_since_last_reply: float | None,
    accessible_channels: list[tuple[str, str]],
    self_state: SelfState,
    profiles: list[UserProfile],
    memories: list[MemoryRecord],
    recent_messages: list[MessageRecord],
    tz: tzinfo = timezone.utc,
    image_message_ids: list[str] | None = None,
    followup_note: str | None = None,
) -> str:
    """Build the dynamic per-turn context block for the agent loop."""
    now_dt = datetime.now(tz)
    now_str = now_dt.strftime("%Y-%m-%d %H:%M %Z")
    if seconds_since_last_reply is None:
        since_reply_str = "haven't spoken in this channel yet"
    elif seconds_since_last_reply < 60:
        since_reply_str = f"{int(seconds_since_last_reply)}s ago"
    elif seconds_since_last_reply < 3600:
        since_reply_str = f"{int(seconds_since_last_reply // 60)}m ago"
    else:
        since_reply_str = f"{seconds_since_last_reply / 3600:.1f}h ago"

    location = (
        f"Direct Message (channel_id={channel_id})"
        if is_dm
        else f"Server '{server_name}', channel #{channel_name} (channel_id={channel_id})"
    )

    if followup_note:
        status_note = (
            f"Scheduled self-followup triggered. Your earlier note to yourself: \"{followup_note}\". "
            "Check the recent messages below and decide naturally whether to follow up or stay silent."
        )
    elif directly_addressed:
        status_note = "Someone just mentioned you, replied to you, or DMed you."
    else:
        status_note = (
            "Nobody directly pinged you—decide naturally whether to chime in, react, "
            "check another channel, or stay silent."
        )

    sections: list[str] = [
        "=== CURRENT DISCORD CONTEXT ===",
        f"Time: {now_str}",
        f"Location: {location}",
        f"Last time you spoke here: {since_reply_str}",
        f"Status: {status_note}",
    ]

    if accessible_channels:
        chan_list = ", ".join(f"{label} (id={cid})" for cid, label in accessible_channels[:25])
        sections.append(f"Other channels you can access: {chan_list}")

    sections.extend(
        [
            "",
            "=== YOUR EVOLVING SELF (shaped by past chats) ===",
            f"Current mood: {self_state.mood}",
            f"Speaking style & traits: {self_state.traits_and_style}",
            f"Interests & opinions: {self_state.interests_and_opinions}",
            f"Server vibe & inside jokes: {self_state.server_vibe}",
        ]
    )

    if profiles:
        sections.append("")
        sections.append("=== PEOPLE IN THIS CHAT ===")
        for p in profiles:
            facts_str = "; ".join(p.facts[-8:]) if p.facts else "nothing specific yet"
            notes_str = p.relationship_notes or "neutral"
            sections.append(
                f"- {p.display_name}: facts=[{facts_str}] | your vibe toward them: {notes_str}"
            )

    if memories:
        sections.append("")
        sections.append("=== RECALLED MEMORIES ===")
        for mem in memories:
            age_days = max(0, int((datetime.now(timezone.utc).timestamp() - mem.created_at) // 86400))
            when = "today" if age_days == 0 else f"{age_days}d ago"
            sections.append(f"- ({when}) {mem.content}")

    sections.append("")
    sections.append("=== RECENT MESSAGES (oldest to newest) ===")
    id_to_author = {m.id: m.author_name for m in recent_messages}
    for m in recent_messages:
        ts = datetime.fromtimestamp(m.created_at, tz=tz).strftime("%H:%M")
        if m.is_bot:
            who = f"{m.author_name} (YOU)"
        elif m.is_external_bot:
            who = f"{m.author_name} [bot]"
        else:
            who = m.author_name
        reply_hint = ""
        if m.reply_to_id:
            target = id_to_author.get(m.reply_to_id, "an earlier message")
            reply_hint = f" (replying to {target})"
        content = m.content if len(m.content) <= 500 else m.content[:500] + "…"
        sections.append(f"[{ts}] [id={m.id}] {who}{reply_hint}: {content}")

    sections.append("")
    if image_message_ids:
        unique_ids = ", ".join(dict.fromkeys(image_message_ids))
        sections.append(
            f"Note: {len(image_message_ids)} image/sticker/custom-emoji visual(s) from message_id(s) [{unique_ids}] "
            "are attached to this turn—you can see them directly. Consider calling `save_image_note` so you remember what was shown later."
        )
    sections.append(
        "Decide what you want to do now: call tools to act (`send_message`, `add_reaction`, `read_channel`, etc.), "
        "reply directly, or call `ignore` with a brief 1-sentence reason if you choose to stay silent."
    )
    return "\n".join(sections)
