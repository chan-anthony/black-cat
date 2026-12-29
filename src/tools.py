from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from datetime import datetime, timezone, tzinfo
from typing import Any

import discord

from .config import BehaviorConfig
from .memory import MemoryDB, MemoryRetriever

logger = logging.getLogger(__name__)
IMAGE_NOTE_RE = re.compile(r"\[image description: [^\]]+\]")

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": (
                "Send a chat message to an allowed Discord channel. Call this multiple times "
                "for natural multi-message bursts, or pass another allowed channel_id to speak elsewhere."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "channel_id": {"type": "string", "description": "Target Discord channel ID."},
                    "text": {"type": "string", "description": "Message text to send (keep natural and concise)."},
                    "reply_to_message_id": {
                        "type": "string",
                        "description": "Optional message ID to natively reply to (only for older messages, not the very last one).",
                    },
                },
                "required": ["channel_id", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_reaction",
            "description": (
                "Add a single Unicode emoji reaction to a Discord message. "
                "Use selectively—not as a default acknowledgment for every message."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "channel_id": {"type": "string", "description": "Discord channel ID."},
                    "message_id": {"type": "string", "description": "Message ID to react to."},
                    "emoji": {"type": "string", "description": "Single Unicode emoji, e.g. 👀 or 😂."},
                },
                "required": ["channel_id", "message_id", "emoji"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_channel",
            "description": (
                "Read recent messages from an allowed Discord text channel or forum post (thread), "
                "including each message's Discord jump URL so you can link or reference it in a reply. "
                "If given a Forum channel ID, returns a list of its posts (`post_id`, `title`, `url`) "
                "which you can then read by calling `read_channel` with a `post_id`. "
                "Pass `before_message_id` (using `oldest_message_id` from a previous call) to scroll further back."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "channel_id": {"type": "string", "description": "Discord channel ID to read."},
                    "limit": {"type": "integer", "description": "Number of messages to fetch (default 10, max 15)."},
                    "before_message_id": {
                        "type": "string",
                        "description": "Optional message ID cursor to fetch older messages before this ID.",
                    },
                },
                "required": ["channel_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "Search your long-term episodic memory for past conversations, facts, or inside jokes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What you want to remember."},
                    "limit": {"type": "integer", "description": "Maximum memories to return (default 5, max 10)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_followup",
            "description": (
                "Schedule a future wakeup at a specific date and time to re-check a channel and optionally follow up later "
                "(e.g., checking back on someone, waiting after a pause, or setting a reminder)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "channel_id": {"type": "string", "description": "Channel ID to check later."},
                    "run_at": {
                        "type": "string",
                        "description": (
                            "Future local date and time to wake up, e.g. '2026-12-30 14:30' or "
                            "'2026-12-30 14:30:00' (ISO 8601 with timezone offset also accepted; max 365 days ahead)."
                        ),
                    },
                    "note": {"type": "string", "description": "Brief reminder to yourself about why you wanted to check back."},
                },
                "required": ["channel_id", "run_at", "note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_followup",
            "description": (
                "Edit a pending follow-up in this channel (reschedule time and/or update note). "
                "Provide at least one of `run_at` or `note`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "followup_id": {"type": "integer", "description": "Pending follow-up ID to edit."},
                    "run_at": {
                        "type": "string",
                        "description": (
                            "Optional new future local datetime, e.g. '2026-12-30 14:30' "
                            "(ISO 8601 accepted; max 365 days ahead)."
                        ),
                    },
                    "note": {"type": "string", "description": "Optional updated reminder note."},
                },
                "required": ["followup_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_followup",
            "description": "Cancel a pending follow-up in this channel so it will not fire.",
            "parameters": {
                "type": "object",
                "properties": {
                    "followup_id": {"type": "integer", "description": "Pending follow-up ID to cancel."},
                },
                "required": ["followup_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_image_note",
            "description": (
                "Save a brief 1-sentence description of an attached image, sticker, or custom emoji "
                "onto its message in memory so you remember what was shown later."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string", "description": "ID of the message containing the image/sticker/emoji."},
                    "description": {"type": "string", "description": "Brief 1-sentence description of what you saw."},
                },
                "required": ["message_id", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ignore",
            "description": (
                "Stay silent without replying or reacting in Discord, while recording "
                "your private thought on what you just read so you remember it later."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Brief 1-sentence private thought or impression to remember about what you just read.",
                    },
                },
                "required": ["reason"],
            },
        },
    },
]

_TOOL_BY_NAME: dict[str, dict[str, Any]] = {
    tool["function"]["name"]: tool for tool in TOOL_DEFINITIONS
}

_UNSOLICITED_TOOL_ORDER: tuple[str, ...] = (
    "ignore",
    "save_image_note",
    "read_channel",
    "search_memory",
    "schedule_followup",
    "edit_followup",
    "cancel_followup",
    "send_message",
    "add_reaction",
)

UNSOLICITED_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    _TOOL_BY_NAME[name] for name in _UNSOLICITED_TOOL_ORDER if name in _TOOL_BY_NAME
]


def get_tool_definitions(*, unsolicited: bool = False) -> list[dict[str, Any]]:
    """Return tool definitions ordered for the turn type (silence-first on unsolicited turns)."""
    return UNSOLICITED_TOOL_DEFINITIONS if unsolicited else TOOL_DEFINITIONS


def _ok(**data: Any) -> str:
    return json.dumps({"ok": True, **data})


def _err(message: str) -> str:
    return json.dumps({"ok": False, "error": message})


class ToolHarness:
    """Executes model-requested tool calls safely within Discord channel boundaries."""

    def __init__(
        self,
        *,
        client: discord.Client,
        db: MemoryDB,
        retriever: MemoryRetriever,
        behavior: BehaviorConfig,
        bot_name: str,
        allowed_channels: set[int],
        allow_all_channels: bool = False,
        allowed_dm_users: set[int] | None = None,
        debug_fallback_channel_id: int | None = None,
        tz: tzinfo = timezone.utc,
    ) -> None:
        self.client = client
        self.db = db
        self.retriever = retriever
        self.behavior = behavior
        self.bot_name = bot_name
        self.allowed_channels = allowed_channels
        self.allow_all_channels = allow_all_channels
        self.allowed_dm_users = set(allowed_dm_users) if allowed_dm_users else set()
        self.debug_fallback_channel_id = debug_fallback_channel_id
        self.tz = tz

    async def execute(self, name: str, raw_arguments: Any, *, default_channel_id: str) -> str:
        args = self._parse_args(raw_arguments)
        logger.info("Tool call: %s(%s)", name, json.dumps(args, ensure_ascii=False)[:200])

        handlers = {
            "send_message": lambda: self._tool_send_message(args, default_channel_id),
            "add_reaction": lambda: self._tool_add_reaction(args, default_channel_id),
            "read_channel": lambda: self._tool_read_channel(args, default_channel_id),
            "search_memory": lambda: self._tool_search_memory(args),
            "schedule_followup": lambda: self._tool_schedule_followup(args, default_channel_id),
            "edit_followup": lambda: self._tool_edit_followup(args, default_channel_id),
            "cancel_followup": lambda: self._tool_cancel_followup(args, default_channel_id),
            "save_image_note": lambda: self._tool_save_image_note(args, default_channel_id),
            "ignore": lambda: self._tool_ignore(args),
        }
        handler = handlers.get(name)
        if handler is None:
            return _err(f"Unknown tool: {name}")
        try:
            return await handler()
        except Exception as exc:
            logger.warning("Tool %s failed: %s", name, exc)
            return _err(str(exc))

    @staticmethod
    def _parse_args(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    def _is_channel_allowed(self, channel: Any, *, author_id: int | None = None) -> bool:
        if isinstance(channel, discord.DMChannel):
            if not self.allowed_dm_users:
                return False
            recipient = getattr(channel, "recipient", None)
            recipient_id = getattr(recipient, "id", None)
            if recipient_id is not None:
                return recipient_id in self.allowed_dm_users
            return author_id in self.allowed_dm_users if author_id is not None else False
        if self.allow_all_channels:
            return True
        if not self.allowed_channels:
            return False
        if getattr(channel, "id", None) in self.allowed_channels:
            return True
        return isinstance(channel, discord.Thread) and channel.parent_id in self.allowed_channels

    async def _fetch_allowed_raw_channel(self, channel_id_str: str) -> Any | None:
        if not channel_id_str or not str(channel_id_str).isdigit():
            return None
        cid = int(channel_id_str)
        channel = self.client.get_channel(cid)
        if channel is None or (
            isinstance(channel, discord.DMChannel)
            and getattr(channel, "recipient", None) is None
            and self.allowed_dm_users
        ):
            try:
                channel = await self.client.fetch_channel(cid)
            except Exception:
                return None
        return channel if self._is_channel_allowed(channel) else None

    async def _resolve_allowed_channel(self, channel_id_str: str) -> discord.abc.Messageable | None:
        channel = await self._fetch_allowed_raw_channel(channel_id_str)
        return channel if isinstance(channel, discord.abc.Messageable) else None

    @staticmethod
    def _can_send_messages(channel: Any) -> bool:
        guild = getattr(channel, "guild", None)
        me = getattr(guild, "me", None) if guild is not None else None
        if me is None or not hasattr(channel, "permissions_for"):
            return True
        perms = channel.permissions_for(me)
        if isinstance(channel, discord.Thread):
            return bool(getattr(perms, "send_messages_in_threads", perms.send_messages))
        return bool(perms.send_messages)

    async def _resolve_debug_fallback_channel(self) -> discord.abc.Messageable | None:
        if self.debug_fallback_channel_id is None:
            return None
        cid = self.debug_fallback_channel_id
        channel = self.client.get_channel(cid)
        if channel is None:
            try:
                channel = await self.client.fetch_channel(cid)
            except Exception as exc:
                logger.warning("Could not fetch debug fallback channel %s: %s", cid, exc)
                return None
        return channel if isinstance(channel, discord.abc.Messageable) else None

    async def _send_to_debug_fallback(
        self,
        *,
        original_channel: Any,
        original_channel_id: str,
        text: str,
        reply_to_message_id: str | None = None,
    ) -> str | None:
        if self.debug_fallback_channel_id is None:
            return None
        fallback_id_str = str(self.debug_fallback_channel_id)
        if fallback_id_str == original_channel_id:
            return None
        fallback_channel = await self._resolve_debug_fallback_channel()
        if fallback_channel is None:
            return None

        target_msg_id = (
            reply_to_message_id.strip()
            if reply_to_message_id and reply_to_message_id.strip().isdigit()
            else None
        )
        if target_msg_id is None:
            recent = self.db.get_recent_messages(original_channel_id, limit=1)
            if recent and recent[-1].id.isdigit():
                target_msg_id = recent[-1].id

        if target_msg_id:
            guild = getattr(original_channel, "guild", None)
            guild_id = getattr(guild, "id", None) if guild is not None else None
            guild_part = str(guild_id) if guild_id is not None else "@me"
            jump_url = f"https://discord.com/channels/{guild_part}/{original_channel_id}/{target_msg_id}"
            prefix = f"Replying to {jump_url}\n"
        else:
            ch_name = getattr(original_channel, "name", None)
            ch_label = f"#{ch_name} ({original_channel_id})" if ch_name else original_channel_id
            prefix = f"In {ch_label}\n"

        sent = await fallback_channel.send(content=(prefix + text)[:2000])
        sent_at = sent.created_at.timestamp() if getattr(sent, "created_at", None) else time.time()
        self.db.save_message(
            message_id=str(sent.id),
            channel_id=original_channel_id,
            author_id=str(self.client.user.id) if self.client.user else "bot",
            author_name=self.bot_name,
            is_bot=True,
            content=text[:2000],
            reply_to_id=target_msg_id,
            created_at=sent_at,
        )
        self.db.update_last_bot_reply_at(original_channel_id, sent_at)
        logger.info(
            "No write access to channel %s; sent fallback message to debug channel %s",
            original_channel_id,
            fallback_id_str,
        )
        return _ok(
            sent_message_id=str(sent.id),
            channel_id=fallback_id_str,
            fallback_from=original_channel_id,
        )

    async def _tool_send_message(self, args: dict[str, Any], default_channel_id: str) -> str:
        channel_id_str = str(args.get("channel_id") or default_channel_id).strip()
        text = str(args.get("text") or "").strip()
        if not text:
            return _err("text is empty")

        channel = await self._resolve_allowed_channel(channel_id_str)
        if channel is None:
            return _err(f"Channel {channel_id_str} is not accessible")

        raw_reply_to_str = str(args["reply_to_message_id"]).strip() if args.get("reply_to_message_id") else None

        if not self._can_send_messages(channel):
            fallback_res = await self._send_to_debug_fallback(
                original_channel=channel,
                original_channel_id=channel_id_str,
                text=text,
                reply_to_message_id=raw_reply_to_str,
            )
            if fallback_res is not None:
                return fallback_res
            return _err(f"Missing permission to send messages in channel {channel_id_str}")

        reply_to_str = raw_reply_to_str
        recent = self.db.get_recent_messages(channel_id_str, limit=1)
        if reply_to_str and recent and reply_to_str == recent[-1].id:
            reply_to_str = None

        typing_secs = max(
            self.behavior.typing_min_seconds,
            min(self.behavior.typing_max_seconds, len(text) / max(1.0, self.behavior.typing_cps)),
        )
        reference = (
            discord.MessageReference(
                message_id=int(reply_to_str),
                channel_id=int(channel_id_str),
                fail_if_not_exists=False,
            )
            if reply_to_str and reply_to_str.isdigit()
            else None
        )

        try:
            async with channel.typing():
                await asyncio.sleep(typing_secs)
            sent = await channel.send(content=text[:2000], reference=reference)
        except discord.Forbidden:
            fallback_res = await self._send_to_debug_fallback(
                original_channel=channel,
                original_channel_id=channel_id_str,
                text=text,
                reply_to_message_id=raw_reply_to_str,
            )
            if fallback_res is not None:
                return fallback_res
            raise

        sent_at = sent.created_at.timestamp() if getattr(sent, "created_at", None) else time.time()
        self.db.save_message(
            message_id=str(sent.id),
            channel_id=channel_id_str,
            author_id=str(self.client.user.id) if self.client.user else "bot",
            author_name=self.bot_name,
            is_bot=True,
            content=sent.content,
            reply_to_id=reply_to_str,
            created_at=sent_at,
        )
        self.db.update_last_bot_reply_at(channel_id_str, sent_at)
        return _ok(sent_message_id=str(sent.id), channel_id=channel_id_str)

    async def _tool_add_reaction(self, args: dict[str, Any], default_channel_id: str) -> str:
        channel_id_str = str(args.get("channel_id") or default_channel_id).strip()
        message_id_str = str(args.get("message_id") or "").strip()
        emoji = str(args.get("emoji") or "").strip()
        if not message_id_str.isdigit() or not emoji:
            return _err("Invalid message_id or emoji")

        channel = await self._resolve_allowed_channel(channel_id_str)
        if channel is None:
            return _err(f"Channel {channel_id_str} is not accessible")

        msg = await channel.fetch_message(int(message_id_str))
        await msg.add_reaction(emoji)
        self.db.update_last_bot_reaction_at(channel_id_str, time.time())
        return _ok(reacted_with=emoji, message_id=message_id_str)

    async def _tool_read_channel(self, args: dict[str, Any], default_channel_id: str) -> str:
        channel_id_str = str(args.get("channel_id") or default_channel_id).strip()
        limit = max(1, min(15, int(args.get("limit") or 10)))
        before_raw = args.get("before_message_id")
        before_id = str(before_raw).strip() if before_raw and str(before_raw).strip().isdigit() else None

        raw_channel = await self._fetch_allowed_raw_channel(channel_id_str)
        if raw_channel is None:
            return _err(f"Channel {channel_id_str} is not accessible")
        if isinstance(raw_channel, discord.ForumChannel):
            return await self._read_forum_posts(raw_channel, limit=limit)
        if not isinstance(raw_channel, discord.abc.Messageable):
            return _err(f"Channel {channel_id_str} cannot be read")

        guild = getattr(raw_channel, "guild", None)
        guild_part = str(guild.id) if guild else "@me"
        formatted: list[dict[str, str]] = []
        records = self.db.get_recent_messages(channel_id_str, limit=limit, before_message_id=before_id)

        if before_id is None or len(records) < limit:
            try:
                before_obj = discord.Object(id=int(before_id)) if before_id else None
                history = [m async for m in raw_channel.history(limit=limit, before=before_obj)]
                db_by_id = self.db.get_messages_by_ids(str(m.id) for m in history)
                for m in reversed(history):
                    ts = m.created_at.astimezone(self.tz).strftime("%H:%M")
                    is_self = self.client.user is not None and m.author.id == self.client.user.id
                    is_ext_bot = (not is_self) and bool(
                        m.author.bot or getattr(m, "webhook_id", None) is not None
                    )
                    if is_self:
                        who = f"{m.author.display_name} (YOU)"
                    elif is_ext_bot:
                        who = f"{m.author.display_name} [bot]"
                    else:
                        who = m.author.display_name
                    text = m.clean_content.strip()
                    if m.stickers:
                        text = f"{text} [sticker: {', '.join(s.name for s in m.stickers)}]".strip()
                    if m.attachments:
                        text = f"{text} [attached: {', '.join(a.filename for a in m.attachments)}]".strip()
                    for embed in (getattr(m, "embeds", None) or [])[:2]:
                        eparts = [
                            p
                            for p in (
                                (getattr(embed, "title", None) or "").strip(),
                                (getattr(embed, "description", None) or "").strip(),
                            )
                            if p
                        ]
                        if eparts:
                            etext = " ".join(" | ".join(eparts).split())
                            text = f"{text} [embed: {etext}]".strip()
                    cached_msg = db_by_id.get(str(m.id))
                    if cached_msg:
                        img_notes = IMAGE_NOTE_RE.findall(cached_msg.content)
                        if img_notes:
                            text = f"{text} {' '.join(img_notes)}".strip()
                    if text:
                        text = text if len(text) <= 260 else text[:260] + "…"
                        formatted.append({"id": str(m.id), "url": m.jump_url, "line": f"[{ts}] {who}: {text}"})
            except Exception as exc:
                logger.debug("Live history fetch failed for %s: %s", channel_id_str, exc)

        if not formatted and records:
            for m in records:
                ts = datetime.fromtimestamp(m.created_at, tz=self.tz).strftime("%H:%M")
                if m.is_bot:
                    who = f"{m.author_name} (YOU)"
                elif m.is_external_bot:
                    who = f"{m.author_name} [bot]"
                else:
                    who = m.author_name
                text = m.content if len(m.content) <= 260 else m.content[:260] + "…"
                formatted.append(
                    {
                        "id": m.id,
                        "url": f"https://discord.com/channels/{guild_part}/{channel_id_str}/{m.id}",
                        "line": f"[{ts}] {who}: {text}",
                    }
                )

        # Keep messages within a ~2800-char budget per page (accounting for jump URLs)
        kept: list[dict[str, str]] = []
        total = 0
        for item in reversed(formatted):
            item_len = len(item["line"]) + len(item["url"]) + 32
            if total + item_len > 2800 and kept:
                break
            kept.append(item)
            total += item_len
        kept.reverse()

        return _ok(
            channel_id=channel_id_str,
            oldest_message_id=kept[0]["id"] if kept else None,
            messages=kept,
        )

    async def _read_forum_posts(self, forum: discord.ForumChannel, *, limit: int) -> str:
        posts_by_id: dict[int, discord.Thread] = {t.id: t for t in forum.threads}
        if len(posts_by_id) < limit:
            try:
                async for t in forum.archived_threads(limit=limit):
                    posts_by_id.setdefault(t.id, t)
            except Exception as exc:
                logger.debug("Archived thread fetch failed for forum %s: %s", forum.id, exc)

        ordered = sorted(
            posts_by_id.values(),
            key=lambda t: t.last_message_id or t.id,
            reverse=True,
        )[:limit]

        guild_id = forum.guild.id
        kept: list[dict[str, Any]] = []
        total = 0
        for t in ordered:
            item: dict[str, Any] = {
                "post_id": str(t.id),
                "title": t.name if len(t.name) <= 100 else t.name[:100] + "…",
                "tags": [tag.name for tag in getattr(t, "applied_tags", [])][:4],
                "message_count": t.message_count,
                "url": f"https://discord.com/channels/{guild_id}/{t.id}",
            }
            item_len = len(json.dumps(item, ensure_ascii=False)) + 2
            if total + item_len > 2800 and kept:
                break
            kept.append(item)
            total += item_len

        return _ok(
            type="forum",
            forum_id=str(forum.id),
            forum_name=forum.name,
            posts=kept,
            note="Call read_channel with a post_id to read messages inside that post, or send_message with post_id to reply.",
        )

    async def _tool_search_memory(self, args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        limit = max(1, min(10, int(args.get("limit") or 5)))
        if not query:
            return _err("query is empty")

        memories = await self.retriever.recall_by_query(query, limit=limit, min_similarity=0.20)
        now = time.time()
        items = [
            {
                "when": "today" if (d := max(0, int((now - m.created_at) // 86400))) == 0 else f"{d}d ago",
                "importance": m.importance,
                "content": m.content,
            }
            for m in memories
        ]
        return _ok(results=items)

    def _parse_run_at(self, raw: str) -> datetime | None:
        cleaned = raw.strip()
        if not cleaned or ":" not in cleaned:
            return None
        tz_override: tzinfo | None = None
        parts = cleaned.rsplit(None, 1)
        if len(parts) == 2 and parts[1].isalpha():
            abbr = parts[1].upper()
            local_abbr = (datetime.now(self.tz).tzname() or "").upper()
            if abbr in ("UTC", "GMT"):
                cleaned = parts[0]
                tz_override = timezone.utc
            elif local_abbr and abbr == local_abbr:
                cleaned = parts[0]
                tz_override = self.tz
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(cleaned)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz_override or self.tz)
        return dt

    def _validate_future_run_at(self, run_at_raw: str) -> tuple[datetime | None, str | None]:
        dt = self._parse_run_at(run_at_raw)
        if dt is None:
            return None, (
                "Invalid run_at format. Use 'YYYY-MM-DD HH:MM' (or 'YYYY-MM-DD HH:MM:SS') in local time."
            )
        now = time.time()
        due_ts = dt.timestamp()
        if due_ts <= now:
            now_str = datetime.fromtimestamp(now, tz=self.tz).strftime("%a %Y-%m-%d %H:%M:%S %Z")
            return None, (
                f"run_at '{run_at_raw}' is in the past. Current time is {now_str}. Provide a future datetime."
            )
        if due_ts > now + 86400.0 * 365:
            return None, "run_at cannot be more than 365 days in the future."
        return dt, None

    @staticmethod
    def _parse_followup_id(raw: Any) -> int | None:
        if isinstance(raw, bool) or raw is None:
            return None
        if isinstance(raw, int):
            return raw if raw > 0 else None
        s = str(raw).strip().lstrip("#")
        return int(s) if s.isdigit() and int(s) > 0 else None

    def _followup_not_found_err(self, followup_id: int, channel_id_str: str) -> str:
        pending = self.db.get_pending_followups(channel_id_str, limit=10)
        if pending:
            ids = [f.id for f in pending]
            return _err(
                f"Pending follow-up #{followup_id} not found in this channel. "
                f"Valid pending followup_ids here: {ids}."
            )
        return _err(f"Pending follow-up #{followup_id} not found in this channel (no pending follow-ups).")

    async def _tool_schedule_followup(self, args: dict[str, Any], default_channel_id: str) -> str:
        channel_id_str = str(args.get("channel_id") or default_channel_id).strip()
        run_at_raw = str(args.get("run_at") or "").strip()
        note = str(args.get("note") or "").strip()
        if not note:
            return _err("note is empty")

        dt, err = self._validate_future_run_at(run_at_raw)
        if err is not None or dt is None:
            return _err(err or "Invalid run_at")

        if await self._resolve_allowed_channel(channel_id_str) is None:
            return _err(f"Channel {channel_id_str} is not accessible")

        fid = self.db.schedule_followup(channel_id=channel_id_str, due_at=dt.timestamp(), note=note)
        return _ok(
            followup_id=fid,
            channel_id=channel_id_str,
            run_at=dt.astimezone(self.tz).strftime("%Y-%m-%d %H:%M:%S %Z"),
        )

    async def _tool_edit_followup(self, args: dict[str, Any], default_channel_id: str) -> str:
        followup_id = self._parse_followup_id(args.get("followup_id"))
        if followup_id is None:
            return _err("Invalid followup_id")

        run_at_raw = str(args.get("run_at") or "").strip()
        note_raw = str(args.get("note") or "").strip()
        if not run_at_raw and not note_raw:
            return _err("Provide at least one of run_at or note to edit.")

        new_due_ts: float | None = None
        if run_at_raw:
            dt, err = self._validate_future_run_at(run_at_raw)
            if err is not None or dt is None:
                return _err(err or "Invalid run_at")
            new_due_ts = dt.timestamp()

        updated = self.db.update_followup(
            followup_id=followup_id,
            channel_id=default_channel_id,
            due_at=new_due_ts,
            note=note_raw or None,
        )
        if updated is None:
            return self._followup_not_found_err(followup_id, default_channel_id)

        return _ok(
            followup_id=updated.id,
            channel_id=updated.channel_id,
            run_at=datetime.fromtimestamp(updated.due_at, tz=self.tz).strftime("%Y-%m-%d %H:%M:%S %Z"),
            note=updated.note,
        )

    async def _tool_cancel_followup(self, args: dict[str, Any], default_channel_id: str) -> str:
        followup_id = self._parse_followup_id(args.get("followup_id"))
        if followup_id is None:
            return _err("Invalid followup_id")

        if not self.db.cancel_followup(followup_id=followup_id, channel_id=default_channel_id):
            return self._followup_not_found_err(followup_id, default_channel_id)

        return _ok(cancelled_followup_id=followup_id, channel_id=default_channel_id)

    async def _tool_save_image_note(self, args: dict[str, Any], default_channel_id: str) -> str:
        message_id = str(args.get("message_id") or "").strip()
        description = str(args.get("description") or "").strip()
        if not message_id or not description:
            return _err("message_id and description are required")
        if not self.db.append_message_note(message_id, description):
            recent_ids = [m.id for m in self.db.get_recent_messages(default_channel_id, limit=5)]
            if recent_ids:
                return _err(
                    f"Message '{message_id}' not found. Recent valid message_ids in this channel: "
                    f"{recent_ids}. Retry save_image_note with the exact message_id."
                )
            return _err(f"Message '{message_id}' not found.")
        return _ok(saved_for_message_id=message_id)

    async def _tool_ignore(self, args: dict[str, Any]) -> str:
        reason = str(args.get("reason") or "").strip() or "(no reason given)"
        return _ok(ignored=True, reason=reason)
