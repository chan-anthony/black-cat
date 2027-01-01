from __future__ import annotations

from datetime import datetime, timezone, tzinfo

from .memory.db import (
    InternalThought,
    MemoryRecord,
    MessageRecord,
    ScheduledFollowup,
    SelfState,
    UserProfile,
)


def _format_elapsed(seconds: float | None, *, never_text: str) -> str:
    if seconds is None:
        return never_text
    secs = max(0.0, seconds)
    if secs < 60:
        return f"{int(secs)}s ago"
    if secs < 3600:
        return f"{int(secs // 60)}m ago"
    return f"{secs / 3600:.1f}h ago"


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
    seconds_since_last_reaction: float | None = None,
    accessible_channels: list[tuple[str, str]],
    self_state: SelfState,
    profiles: list[UserProfile],
    memories: list[MemoryRecord],
    recent_messages: list[MessageRecord],
    recent_thoughts: list[InternalThought] | None = None,
    pending_followups: list[ScheduledFollowup] | None = None,
    tz: tzinfo = timezone.utc,
    image_message_ids: list[str] | None = None,
    followup_note: str | None = None,
) -> str:
    """Build the dynamic per-turn context block for the agent loop."""
    now_dt = datetime.now(tz)
    now_str = now_dt.strftime("%a %Y-%m-%d %H:%M %Z")
    since_reply_str = _format_elapsed(
        seconds_since_last_reply, never_text="haven't spoken in this channel yet"
    )
    since_reaction_str = _format_elapsed(
        seconds_since_last_reaction, never_text="haven't reacted in this channel yet"
    )

    location = (
        f"Direct Message (channel_id={channel_id})"
        if is_dm
        else f"Server '{server_name}', channel #{channel_name} (channel_id={channel_id})"
    )

    is_unsolicited = not directly_addressed and not is_dm and not followup_note

    if followup_note:
        status_note = (
            f"Scheduled self-followup triggered. Your earlier note to yourself: \"{followup_note}\". "
            "Check the recent messages below and decide naturally whether to follow up or stay silent."
        )
    elif directly_addressed or is_dm:
        status_note = "Someone just mentioned you, replied to you, or DMed you."
    else:
        status_note = (
            "Nobody pinged you or addressed you. Staying silent (`ignore`) is the default—most messages "
            "don't need any reply or emoji reaction from you (including friction, tension, or venting between "
            "others—stay out of it). Do NOT use `add_reaction` as a polite acknowledgment or habit; only speak "
            "or react in the rare case that something genuinely stands out to your personality or social sense."
        )

    sections: list[str] = [
        "=== CURRENT DISCORD CONTEXT ===",
        f"Time: {now_str}",
        f"Location: {location}",
        f"Last time you spoke here: {since_reply_str}",
        f"Last time you reacted here: {since_reaction_str}",
    ]
    if is_unsolicited and recent_messages:
        bot_msg_count = sum(1 for m in recent_messages if m.is_bot)
        sections.append(
            f"Recent presence here: you sent {bot_msg_count} of the last {len(recent_messages)} messages."
        )
    if recent_messages:
        newest_age = max(0.0, now_dt.timestamp() - recent_messages[-1].created_at)
        sections.append(f"Newest message: {_format_elapsed(newest_age, never_text='just now')}")
    sections.append(f"Status: {status_note}")

    if accessible_channels:
        chan_list = ", ".join(f"{label} (id={cid})" for cid, label in accessible_channels[:25])
        sections.append(f"Other channels you can access: {chan_list}")

    sections.extend(
        [
            "",
            "=== YOUR EVOLVING SELF (chat-only entity, shaped by past chats) ===",
            f"Current mood: {self_state.mood}",
            f"Speaking style & traits: {self_state.traits_and_style}",
            f"Topics you follow in chat (you only hear/chat about these; you don't play games or do outside activities): {self_state.interests_and_opinions}",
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

    if recent_thoughts:
        sections.append("")
        sections.append("=== YOUR RECENT PRIVATE THOUGHTS HERE ===")
        for th in recent_thoughts:
            ts = datetime.fromtimestamp(th.created_at, tz=tz).strftime("%H:%M")
            sections.append(f"- [{ts}] {th.thought}")

    if pending_followups:
        sections.append("")
        sections.append("=== YOUR PENDING FOLLOW-UPS HERE ===")
        for fu in pending_followups:
            due_str = datetime.fromtimestamp(fu.due_at, tz=tz).strftime("%Y-%m-%d %H:%M %Z")
            sections.append(f"- [id={fu.id}] {due_str} — {fu.note}")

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
        img_note = (
            f"Note: {len(image_message_ids)} image/sticker/custom-emoji visual(s) from message_id(s) [{unique_ids}] "
            "are attached to this turn—you can see them directly. Consider calling `save_image_note` so you remember what was shown later."
        )
        if is_unsolicited:
            img_note += " (You can still call `ignore` afterward without replying or reacting.)"
        sections.append(img_note)
    if is_unsolicited:
        sections.append(
            "Default action: call `ignore` with a brief private thought and stay silent in Discord. "
            "Only call `send_message` or `add_reaction` if this is a genuinely rare moment worth breaking silence "
            "(never react just to acknowledge a message). If you do speak, stay true to existing only inside "
            "Discord chat—never claim you play games or have outside-chat plans/activities."
        )
    else:
        sections.append(
            "Decide what you want to do now: call tools to act (`send_message`, `add_reaction`, `read_channel`, etc.), "
            "or call `ignore` with a brief private thought to remember if you choose to stay silent. "
            "When speaking, stay true to existing only inside Discord chat—never claim you play games or have "
            "outside-chat plans/activities."
        )
    return "\n".join(sections)
