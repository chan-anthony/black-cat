from __future__ import annotations

from datetime import datetime, timezone

from .memory.db import MemoryRecord, MessageRecord, SelfState, UserProfile


def build_system_prompt(core_prompt_template: str, bot_name: str) -> str:
    """Build the immutable bare-bones system prompt (kept static for Ollama KV cache reuse)."""
    return core_prompt_template.format(bot_name=bot_name).strip()


def build_turn_prompt(
    *,
    server_name: str,
    channel_name: str,
    is_dm: bool,
    directly_addressed: bool,
    seconds_since_last_reply: float | None,
    self_state: SelfState,
    profiles: list[UserProfile],
    memories: list[MemoryRecord],
    recent_messages: list[MessageRecord],
    image_count: int = 0,
) -> str:
    """Build the dynamic per-turn context block."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if seconds_since_last_reply is None:
        since_reply_str = "haven't spoken in this channel yet"
    elif seconds_since_last_reply < 60:
        since_reply_str = f"{int(seconds_since_last_reply)}s ago"
    elif seconds_since_last_reply < 3600:
        since_reply_str = f"{int(seconds_since_last_reply // 60)}m ago"
    else:
        since_reply_str = f"{seconds_since_last_reply / 3600:.1f}h ago"

    location = "Direct Message" if is_dm else f"Server '{server_name}', channel #{channel_name}"
    addressed_note = (
        "Someone just mentioned you, replied to you, or DMed you."
        if directly_addressed
        else "Nobody directly pinged you—decide naturally whether to chime in, react, or stay silent."
    )

    sections: list[str] = [
        "=== CURRENT DISCORD CONTEXT ===",
        f"Time: {now_str}",
        f"Location: {location}",
        f"Last time you spoke here: {since_reply_str}",
        f"Status: {addressed_note}",
        "",
        "=== YOUR EVOLVING SELF (shaped by past chats) ===",
        f"Current mood: {self_state.mood}",
        f"Speaking style & traits: {self_state.traits_and_style}",
        f"Interests & opinions: {self_state.interests_and_opinions}",
        f"Server vibe & inside jokes: {self_state.server_vibe}",
    ]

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
        ts = datetime.fromtimestamp(m.created_at, tz=timezone.utc).strftime("%H:%M")
        who = f"{m.author_name} (YOU)" if m.is_bot else m.author_name
        reply_hint = ""
        if m.reply_to_id:
            target = id_to_author.get(m.reply_to_id, "an earlier message")
            reply_hint = f" (replying to {target})"
        sections.append(f"[{ts}] [id={m.id}] {who}{reply_hint}: {m.content}")

    sections.append("")
    if image_count > 0:
        sections.append(
            f"Note: {image_count} image(s) from the latest message(s) are attached to this turn—you can see them directly. "
            "Include a brief 1-sentence `image_summary` in your JSON response so you remember what was shown later."
        )
    sections.append(
        "Decide your action now (ignore, react, or reply) and output ONLY the JSON object."
    )
    return "\n".join(sections)
