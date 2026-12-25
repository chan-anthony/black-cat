from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone, tzinfo
from typing import Any

import discord

from .config import BehaviorConfig
from .memory import MemoryDB, MemoryRetriever

logger = logging.getLogger(__name__)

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
                    "channel_id": {
                        "type": "string",
                        "description": "Target Discord channel ID.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Message text to send (keep natural and concise).",
                    },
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
            "description": "Add a single Unicode emoji reaction to a Discord message.",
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
                    "limit": {
                        "type": "integer",
                        "description": "Number of messages to fetch (default 10, max 15).",
                    },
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
                    "limit": {
                        "type": "integer",
                        "description": "Maximum memories to return (default 5, max 10).",
                    },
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
                "Schedule a future wakeup to re-check a channel and optionally follow up later "
                "(e.g., checking back on someone or continuing a thought after a pause)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "channel_id": {"type": "string", "description": "Channel ID to check later."},
                    "delay_seconds": {
                        "type": "number",
                        "description": "Seconds from now before waking up (minimum 5).",
                    },
                    "note": {
                        "type": "string",
                        "description": "Brief reminder to yourself about why you wanted to check back.",
                    },
                },
                "required": ["channel_id", "delay_seconds", "note"],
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
                    "message_id": {
                        "type": "string",
                        "description": "ID of the message containing the image/sticker/emoji.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Brief 1-sentence description of what you saw.",
                    },
                },
                "required": ["message_id", "description"],
            },
        },
    },
]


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
        allow_dms: bool = False,
        tz: tzinfo = timezone.utc,
    ) -> None:
        self.client = client
        self.db = db
        self.retriever = retriever
        self.behavior = behavior
        self.bot_name = bot_name
        self.allowed_channels = allowed_channels
        self.allow_all_channels = allow_all_channels
        self.allow_dms = allow_dms
        self.tz = tz

    async def execute(
        self,
        name: str,
        raw_arguments: Any,
        *,
        default_channel_id: str,
    ) -> str:
        args = self._parse_args(raw_arguments)
        logger.info("Tool call: %s(%s)", name, json.dumps(args, ensure_ascii=False)[:200])

        try:
            if name == "send_message":
                return await self._tool_send_message(args, default_channel_id)
            if name == "add_reaction":
                return await self._tool_add_reaction(args, default_channel_id)
            if name == "read_channel":
                return await self._tool_read_channel(args, default_channel_id)
            if name == "search_memory":
                return await self._tool_search_memory(args)
            if name == "schedule_followup":
                return await self._tool_schedule_followup(args, default_channel_id)
            if name == "save_image_note":
                return self._tool_save_image_note(args)
            return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})
        except Exception as exc:
            logger.warning("Tool %s failed: %s", name, exc)
            return json.dumps({"ok": False, "error": str(exc)})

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

    def _is_channel_allowed(self, channel: Any) -> bool:
        if isinstance(channel, discord.DMChannel):
            return self.allow_dms
        if self.allow_all_channels:
            return True
        if not self.allowed_channels:
            return False
        if getattr(channel, "id", None) in self.allowed_channels:
            return True
        if isinstance(channel, discord.Thread) and channel.parent_id in self.allowed_channels:
            return True
        return False

    async def _fetch_allowed_raw_channel(self, channel_id_str: str) -> Any | None:
        if not channel_id_str or not str(channel_id_str).isdigit():
            return None
        cid = int(channel_id_str)
        channel = self.client.get_channel(cid)
        if channel is None:
            try:
                channel = await self.client.fetch_channel(cid)
            except Exception:
                return None
        if not self._is_channel_allowed(channel):
            return None
        return channel

    async def _resolve_allowed_channel(
        self, channel_id_str: str
    ) -> discord.abc.Messageable | None:
        channel = await self._fetch_allowed_raw_channel(channel_id_str)
        if not isinstance(channel, discord.abc.Messageable):
            return None
        return channel

    async def _tool_send_message(
        self, args: dict[str, Any], default_channel_id: str
    ) -> str:
        channel_id_str = str(args.get("channel_id") or default_channel_id).strip()
        text = str(args.get("text") or "").strip()
        if not text:
            return json.dumps({"ok": False, "error": "text is empty"})

        channel = await self._resolve_allowed_channel(channel_id_str)
        if channel is None:
            return json.dumps({"ok": False, "error": f"Channel {channel_id_str} is not accessible"})

        reply_to = args.get("reply_to_message_id")
        reply_to_str = str(reply_to).strip() if reply_to else None

        # Avoid noisy reply ping if targeting the very latest message in that channel
        recent = self.db.get_recent_messages(channel_id_str, limit=1)
        if reply_to_str and recent and reply_to_str == recent[-1].id:
            reply_to_str = None

        typing_secs = max(
            self.behavior.typing_min_seconds,
            min(self.behavior.typing_max_seconds, len(text) / max(1.0, self.behavior.typing_cps)),
        )
        async with channel.typing():
            await asyncio.sleep(typing_secs)

        reference: discord.MessageReference | None = None
        if reply_to_str and reply_to_str.isdigit():
            reference = discord.MessageReference(
                message_id=int(reply_to_str),
                channel_id=int(channel_id_str),
                fail_if_not_exists=False,
            )

        sent = await channel.send(content=text[:2000], reference=reference)
        now = time.time()
        self.db.save_message(
            message_id=str(sent.id),
            channel_id=channel_id_str,
            author_id=str(self.client.user.id) if self.client.user else "bot",
            author_name=self.bot_name,
            is_bot=True,
            content=sent.content,
            reply_to_id=reply_to_str,
            created_at=now,
        )
        self.db.update_last_bot_reply_at(channel_id_str, now)
        return json.dumps({"ok": True, "sent_message_id": str(sent.id), "channel_id": channel_id_str})

    async def _tool_add_reaction(
        self, args: dict[str, Any], default_channel_id: str
    ) -> str:
        channel_id_str = str(args.get("channel_id") or default_channel_id).strip()
        message_id_str = str(args.get("message_id") or "").strip()
        emoji = str(args.get("emoji") or "").strip()
        if not message_id_str.isdigit() or not emoji:
            return json.dumps({"ok": False, "error": "Invalid message_id or emoji"})

        channel = await self._resolve_allowed_channel(channel_id_str)
        if channel is None:
            return json.dumps({"ok": False, "error": f"Channel {channel_id_str} is not accessible"})

        msg = await channel.fetch_message(int(message_id_str))
        await msg.add_reaction(emoji)
        return json.dumps({"ok": True, "reacted_with": emoji, "message_id": message_id_str})

    async def _tool_read_channel(
        self, args: dict[str, Any], default_channel_id: str
    ) -> str:
        channel_id_str = str(args.get("channel_id") or default_channel_id).strip()
        limit = max(1, min(15, int(args.get("limit") or 10)))
        before_raw = args.get("before_message_id")
        before_id = str(before_raw).strip() if before_raw and str(before_raw).strip().isdigit() else None

        raw_channel = await self._fetch_allowed_raw_channel(channel_id_str)
        if raw_channel is None:
            return json.dumps({"ok": False, "error": f"Channel {channel_id_str} is not accessible"})

        if isinstance(raw_channel, discord.ForumChannel):
            return await self._read_forum_posts(raw_channel, limit=limit)

        if not isinstance(raw_channel, discord.abc.Messageable):
            return json.dumps({"ok": False, "error": f"Channel {channel_id_str} cannot be read"})

        channel = raw_channel

        guild = getattr(channel, "guild", None)
        guild_part = str(guild.id) if guild else "@me"

        formatted: list[dict[str, str]] = []
        records = self.db.get_recent_messages(
            channel_id_str, limit=limit, before_message_id=before_id
        )
        if len(records) < limit:
            # Fetch live Discord history so the bot can also read messages from before it started
            try:
                before_obj = discord.Object(id=int(before_id)) if before_id else None
                history = [m async for m in channel.history(limit=limit, before=before_obj)]
                for m in reversed(history):
                    ts = m.created_at.astimezone(self.tz).strftime("%H:%M")
                    is_self = self.client.user is not None and m.author.id == self.client.user.id
                    who = f"{m.author.display_name} (YOU)" if is_self else m.author.display_name
                    text = m.clean_content.strip()
                    if m.stickers:
                        text = f"{text} [sticker: {', '.join(s.name for s in m.stickers)}]".strip()
                    if m.attachments:
                        text = f"{text} [attached: {', '.join(a.filename for a in m.attachments)}]".strip()
                    if text:
                        if len(text) > 260:
                            text = text[:260] + "…"
                        formatted.append(
                            {
                                "id": str(m.id),
                                "url": m.jump_url,
                                "line": f"[{ts}] {who}: {text}",
                            }
                        )
            except Exception as exc:
                logger.debug("Live history fetch failed for %s: %s", channel_id_str, exc)

        if not formatted and records:
            for m in records:
                ts = datetime.fromtimestamp(m.created_at, tz=self.tz).strftime("%H:%M")
                who = f"{m.author_name} (YOU)" if m.is_bot else m.author_name
                text = m.content if len(m.content) <= 260 else m.content[:260] + "…"
                formatted.append(
                    {
                        "id": m.id,
                        "url": f"https://discord.com/channels/{guild_part}/{channel_id_str}/{m.id}",
                        "line": f"[{ts}] {who}: {text}",
                    }
                )

        # Keep messages within a ~2800-char budget per page (accounting for jump URLs) so scrolling stays inside num_ctx
        budget = 2800
        kept: list[dict[str, str]] = []
        total = 0
        for item in reversed(formatted):
            item_len = len(item["line"]) + len(item["url"]) + 32
            if total + item_len > budget and kept:
                break
            kept.append(item)
            total += item_len
        kept.reverse()

        oldest_id = kept[0]["id"] if kept else None
        return json.dumps(
            {
                "ok": True,
                "channel_id": channel_id_str,
                "oldest_message_id": oldest_id,
                "messages": kept,
            }
        )

    async def _read_forum_posts(self, forum: discord.ForumChannel, *, limit: int) -> str:
        """List recent posts (active + archived threads) in a Discord Forum channel within a strict char budget."""
        posts_by_id: dict[int, discord.Thread] = {t.id: t for t in forum.threads}
        if len(posts_by_id) < limit:
            try:
                async for t in forum.archived_threads(limit=limit):
                    posts_by_id.setdefault(t.id, t)
            except Exception as exc:
                logger.debug("Archived thread fetch failed for forum %s: %s", forum.id, exc)

        # Sort newest activity first
        ordered = sorted(
            posts_by_id.values(),
            key=lambda t: t.last_message_id or t.id,
            reverse=True,
        )[:limit]

        guild_id = forum.guild.id
        budget = 2800
        kept: list[dict[str, Any]] = []
        total = 0
        for t in ordered:
            title = t.name if len(t.name) <= 100 else t.name[:100] + "…"
            tags = [tag.name for tag in getattr(t, "applied_tags", [])][:4]
            item: dict[str, Any] = {
                "post_id": str(t.id),
                "title": title,
                "tags": tags,
                "message_count": t.message_count,
                "url": f"https://discord.com/channels/{guild_id}/{t.id}",
            }
            item_len = len(json.dumps(item, ensure_ascii=False)) + 2
            if total + item_len > budget and kept:
                break
            kept.append(item)
            total += item_len

        return json.dumps(
            {
                "ok": True,
                "type": "forum",
                "forum_id": str(forum.id),
                "forum_name": forum.name,
                "posts": kept,
                "note": "Call read_channel with a post_id to read messages inside that post, or send_message with post_id to reply.",
            }
        )

    async def _tool_search_memory(self, args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        limit = max(1, min(10, int(args.get("limit") or 5)))
        if not query:
            return json.dumps({"ok": False, "error": "query is empty"})

        memories = await self.retriever.recall_by_query(query, limit=limit, min_similarity=0.20)
        now = time.time()
        items = []
        for mem in memories:
            age_days = max(0, int((now - mem.created_at) // 86400))
            when = "today" if age_days == 0 else f"{age_days}d ago"
            items.append({"when": when, "importance": mem.importance, "content": mem.content})
        return json.dumps({"ok": True, "results": items})

    async def _tool_schedule_followup(
        self, args: dict[str, Any], default_channel_id: str
    ) -> str:
        channel_id_str = str(args.get("channel_id") or default_channel_id).strip()
        delay = float(args.get("delay_seconds") or 60.0)
        note = str(args.get("note") or "").strip()
        if not note:
            return json.dumps({"ok": False, "error": "note is empty"})

        channel = await self._resolve_allowed_channel(channel_id_str)
        if channel is None:
            return json.dumps({"ok": False, "error": f"Channel {channel_id_str} is not accessible"})

        fid = self.db.schedule_followup(
            channel_id=channel_id_str,
            delay_seconds=delay,
            note=note,
        )
        return json.dumps({"ok": True, "followup_id": fid, "channel_id": channel_id_str, "delay_seconds": delay})

    def _tool_save_image_note(self, args: dict[str, Any]) -> str:
        message_id = str(args.get("message_id") or "").strip()
        description = str(args.get("description") or "").strip()
        if not message_id or not description:
            return json.dumps({"ok": False, "error": "message_id and description are required"})
        self.db.append_message_note(message_id, description)
        return json.dumps({"ok": True, "saved_for_message_id": message_id})
