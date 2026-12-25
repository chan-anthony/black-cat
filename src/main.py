from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import signal
import time
from typing import Any

import discord
import httpx
from PIL import Image

from .config import CoreConfig, Settings
from .memory import Embedder, MemoryConsolidator, MemoryDB, MemoryRetriever
from .ollama_client import OllamaClient
from .prompt_builder import build_system_prompt, build_turn_prompt
from .tools import TOOL_DEFINITIONS, ToolHarness

logger = logging.getLogger("black-cat")

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
CUSTOM_EMOJI_RE = re.compile(r"<(a?):([a-zA-Z0-9_]+):(\d+)>")
DISCORD_MSG_URL_RE = re.compile(
    r"https?://(?:ptb\.|canary\.)?discord(?:app)?\.com/channels/(?:\d+|@me)/(\d+)/(\d+)"
)


class BlackCatBot(discord.Client):
    def __init__(
        self,
        *,
        settings: Settings,
        core_config: CoreConfig,
        db: MemoryDB,
        embedder: Embedder,
        ollama: OllamaClient,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        intents.reactions = True
        super().__init__(intents=intents)

        self.settings = settings
        self.core_config = core_config
        self.behavior = core_config.behavior
        self.allowed_channels = settings.parsed_allowed_channels()
        self.allow_all_channels = settings.allow_all_channels
        self.allow_dms = settings.allow_dms
        self.tz = settings.zoneinfo()

        self.db = db
        self.embedder = embedder
        self.ollama = ollama
        self.retriever = MemoryRetriever(db=db, embedder=embedder)
        self.harness = ToolHarness(
            client=self,
            db=db,
            retriever=self.retriever,
            behavior=self.behavior,
            bot_name=settings.bot_name,
            allowed_channels=self.allowed_channels,
            allow_all_channels=self.allow_all_channels,
            allow_dms=self.allow_dms,
            tz=self.tz,
        )
        self.consolidator = MemoryConsolidator(
            db=db,
            embedder=embedder,
            ollama=ollama,
            behavior=self.behavior,
            bot_name=settings.bot_name,
        )
        self.system_prompt = build_system_prompt(core_config.core_prompt, settings.bot_name)

        # Per-channel debounce timers, active eval locks/tasks, direct-address flags, and buffered images
        self._debounce_tasks: dict[int, asyncio.Task[None]] = {}
        self._active_eval_tasks: set[asyncio.Task[None]] = set()
        self._channel_locks: dict[int, asyncio.Lock] = {}
        self._pending_direct: dict[int, bool] = {}
        self._pending_images: dict[int, list[tuple[str, str]]] = {}
        self._seeded_channels: set[int] = set()
        self._cdn_client = httpx.AsyncClient(timeout=httpx.Timeout(10.0))

        self._followup_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    async def setup_hook(self) -> None:
        await self.ollama.health_check()
        self.consolidator.start()
        self._followup_task = asyncio.create_task(self._followup_loop(), name="followup-poller")

    async def close(self) -> None:
        self._stop_event.set()
        if self._followup_task is not None:
            self._followup_task.cancel()
            try:
                await self._followup_task
            except asyncio.CancelledError:
                pass
        for task in self._debounce_tasks.values():
            task.cancel()
        self._debounce_tasks.clear()
        for task in list(self._active_eval_tasks):
            task.cancel()
        self._active_eval_tasks.clear()
        await self.consolidator.stop()
        await self._cdn_client.aclose()
        await self.ollama.close()
        self.db.close()
        await super().close()

    async def on_ready(self) -> None:
        channels_summary = (
            "ALL"
            if self.allow_all_channels
            else (sorted(self.allowed_channels) if self.allowed_channels else "NONE")
        )
        logger.info(
            "Logged in as %s (id=%s) | model=%s | allowed_channels=%s | allow_dms=%s",
            self.user,
            self.user.id if self.user else "?",
            self.settings.ollama_model,
            channels_summary,
            self.allow_dms,
        )
        if not self.allow_all_channels and not self.allowed_channels:
            logger.warning(
                "No guild channels are enabled (ALLOWED_CHANNEL_IDS is empty and ALLOW_ALL_CHANNELS=false)."
            )

    async def on_message(self, message: discord.Message) -> None:
        if self.user is None:
            return
        if message.author.bot or message.author.id == self.user.id:
            return

        if not self._is_channel_allowed(message.channel):
            return

        is_dm = isinstance(message.channel, discord.DMChannel)

        clean_content = self._clean_content(message)
        if not clean_content:
            return

        ref_notes = await self._resolve_references(message)
        if ref_notes:
            clean_content = f"{clean_content} {' '.join(ref_notes)}".strip()

        reply_to_id = (
            str(message.reference.message_id)
            if message.reference and message.reference.message_id
            else None
        )
        now = time.time()

        # Always store incoming messages so working memory & consolidation stay complete
        self.db.save_message(
            message_id=str(message.id),
            channel_id=str(message.channel.id),
            author_id=str(message.author.id),
            author_name=message.author.display_name,
            is_bot=False,
            content=clean_content,
            reply_to_id=reply_to_id,
            created_at=now,
        )

        directly_addressed = is_dm or self._is_directly_addressed(message)
        channel_id = message.channel.id
        if directly_addressed:
            self._pending_direct[channel_id] = True

        # Extract & resize visual assets (attachments, stickers, custom emojis)
        extracted = await self._extract_visuals(message)
        if extracted:
            buf = self._pending_images.setdefault(channel_id, [])
            buf.extend((str(message.id), img_b64) for img_b64 in extracted)
            if len(buf) > self.behavior.max_images_per_turn:
                self._pending_images[channel_id] = buf[-self.behavior.max_images_per_turn :]

        # Debounce rapid-fire messages in the same channel
        existing = self._debounce_tasks.get(channel_id)
        if existing and not existing.done():
            existing.cancel()

        self._debounce_tasks[channel_id] = asyncio.create_task(
            self._debounced_evaluate(message.channel),
            name=f"debounce-{channel_id}",
        )

    async def _debounced_evaluate(self, channel: discord.abc.Messageable) -> None:
        channel_id = channel.id
        try:
            await asyncio.sleep(self.behavior.debounce_seconds)
        except asyncio.CancelledError:
            return

        # Detach from debounce map once the timer fires so new messages cannot cancel an active agent loop
        current = asyncio.current_task()
        if self._debounce_tasks.get(channel_id) is current:
            self._debounce_tasks.pop(channel_id, None)
        if current is not None:
            self._active_eval_tasks.add(current)

        try:
            lock = self._channel_locks.setdefault(channel_id, asyncio.Lock())
            async with lock:
                await self._evaluate_channel(channel)
        finally:
            if current is not None:
                self._active_eval_tasks.discard(current)

    async def _evaluate_channel(self, channel: discord.abc.Messageable) -> None:
        channel_id = channel.id
        directly_addressed = self._pending_direct.pop(channel_id, False)
        pending_images = self._pending_images.pop(channel_id, [])
        is_dm = isinstance(channel, discord.DMChannel)

        # Check if this message continues an active back-and-forth right after the bot spoke
        continuing_conversation = self._is_continuing_conversation(str(channel_id))

        # Cooldown check (bypassed when directly addressed, in DMs, or continuing right after the bot's reply)
        last_reply_at = self.db.get_last_bot_reply_at(str(channel_id))
        now = time.time()
        seconds_since_reply = (now - last_reply_at) if last_reply_at > 0 else None
        if (
            not directly_addressed
            and not continuing_conversation
            and seconds_since_reply is not None
            and seconds_since_reply < self.behavior.channel_cooldown_seconds
        ):
            logger.info(
                "Channel %s on cooldown (%.1fs < %.1fs); skipping unsolicited check.",
                channel_id,
                seconds_since_reply,
                self.behavior.channel_cooldown_seconds,
            )
            return

        try:
            await self._run_agent_loop(
                channel=channel,
                is_dm=is_dm,
                directly_addressed=directly_addressed,
                seconds_since_reply=seconds_since_reply,
                pending_images=pending_images,
            )
        except Exception:
            logger.exception("Agent loop failed for channel %s", channel_id)

    def _is_continuing_conversation(self, channel_id: str) -> bool:
        """Return True if the newest user burst immediately follows a bot reply (or overlapped with one)."""
        recent = self.db.get_recent_messages(channel_id, limit=6)
        if not recent:
            return False
        # If the bot replied concurrently while the user was typing, let the queued check see the user's message
        if recent[-1].is_bot:
            return True
        # Walk back past the newest user's consecutive burst messages
        latest_author = recent[-1].author_id
        idx = len(recent) - 1
        while idx >= 0 and not recent[idx].is_bot and recent[idx].author_id == latest_author:
            idx -= 1
        return idx >= 0 and recent[idx].is_bot

    async def _followup_loop(self) -> None:
        logger.info("Scheduled follow-up poller started.")
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self.behavior.followup_poll_seconds
                )
                break
            except asyncio.TimeoutError:
                pass

            try:
                due_items = self.db.pop_due_followups()
                for item in due_items:
                    channel = await self.harness._resolve_allowed_channel(item.channel_id)
                    if channel is None:
                        continue
                    is_dm = isinstance(channel, discord.DMChannel)
                    last_reply_at = self.db.get_last_bot_reply_at(item.channel_id)
                    since = (time.time() - last_reply_at) if last_reply_at > 0 else None
                    logger.info(
                        "Waking up for scheduled follow-up #%d in channel %s: %s",
                        item.id,
                        item.channel_id,
                        item.note,
                    )
                    await self._run_agent_loop(
                        channel=channel,
                        is_dm=is_dm,
                        directly_addressed=False,
                        seconds_since_reply=since,
                        pending_images=[],
                        followup_note=item.note,
                    )
            except Exception:
                logger.exception("Error in scheduled follow-up poller")

    async def _run_agent_loop(
        self,
        *,
        channel: discord.abc.Messageable,
        is_dm: bool,
        directly_addressed: bool,
        seconds_since_reply: float | None,
        pending_images: list[tuple[str, str]],
        followup_note: str | None = None,
    ) -> None:
        channel_id_str = str(channel.id)
        recent = self.db.get_recent_messages(
            channel_id_str, limit=self.behavior.working_memory_messages
        )
        # Auto-seed sparse channels from live Discord history once to avoid an extra read_channel round-trip
        if (
            channel.id not in self._seeded_channels
            and len(recent) < self.behavior.working_memory_messages
        ):
            self._seeded_channels.add(channel.id)
            await self._seed_channel_history(channel)
            recent = self.db.get_recent_messages(
                channel_id_str, limit=self.behavior.working_memory_messages
            )
        if not recent and not followup_note:
            return

        participant_ids = [m.author_id for m in recent if not m.is_bot]
        profiles = self.db.get_user_profiles(participant_ids)
        memories = await self.retriever.recall(
            recent, limit=self.behavior.recalled_memories_limit
        )
        self_state = self.db.get_self_state()

        guild = getattr(channel, "guild", None)
        server_name = guild.name if guild else "DM"
        if isinstance(channel, discord.Thread) and channel.parent is not None:
            channel_name = f"{channel.parent.name} > {channel.name}"
        else:
            channel_name = getattr(channel, "name", "dm")
        accessible_channels = self._list_accessible_channels(exclude_channel_id=channel.id)

        image_message_ids = [mid for mid, _ in pending_images]
        images_b64 = [b64 for _, b64 in pending_images]

        user_prompt = build_turn_prompt(
            server_name=server_name,
            channel_id=channel_id_str,
            channel_name=channel_name,
            is_dm=is_dm,
            directly_addressed=directly_addressed,
            seconds_since_last_reply=seconds_since_reply,
            accessible_channels=accessible_channels,
            self_state=self_state,
            profiles=profiles,
            memories=memories,
            recent_messages=recent,
            tz=self.tz,
            image_message_ids=image_message_ids or None,
            followup_note=followup_note,
        )

        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if images_b64:
            user_msg["images"] = images_b64

        conversation: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            user_msg,
        ]

        # Conservative char budget (~2.2 chars/token to safely cover mixed English/CJK + tool schemas)
        max_conv_chars = max(6000, int(self.settings.ollama_num_ctx * 2.2))

        for step in range(self.behavior.max_tool_steps):
            self._compact_old_tool_results(conversation, max_chars=max_conv_chars)
            if step == 0 and directly_addressed:
                async with channel.typing():
                    assistant_msg = await self.ollama.chat_with_tools(
                        messages=conversation,
                        tools=TOOL_DEFINITIONS,
                        temperature=0.8,
                    )
            else:
                assistant_msg = await self.ollama.chat_with_tools(
                    messages=conversation,
                    tools=TOOL_DEFINITIONS,
                    temperature=0.8,
                )
            # Fallback for custom Ollama Modelfile templates that 500 on `role: "tool"`
            if assistant_msg is None and step > 0 and any(
                m.get("role") == "tool" for m in conversation
            ):
                logger.warning(
                    "Retrying step %d with user-formatted tool observations (Modelfile compatibility fallback).",
                    step + 1,
                )
                conversation = self._flatten_tool_messages(conversation)
                assistant_msg = await self.ollama.chat_with_tools(
                    messages=conversation,
                    tools=TOOL_DEFINITIONS,
                    temperature=0.8,
                )
            if not assistant_msg:
                break

            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                raw_reason = " ".join(str(assistant_msg.get("content") or "").split())
                reason = (raw_reason[:200] + "…") if len(raw_reason) > 200 else (raw_reason or "(no reason given)")
                if step == 0:
                    logger.info("Channel %s ignored: %s", channel_id_str, reason)
                else:
                    logger.info(
                        "Channel %s finished after %d step(s): %s",
                        channel_id_str,
                        step,
                        reason,
                    )
                break

            clean_assistant: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_msg.get("content") or "",
                "tool_calls": tool_calls,
            }
            conversation.append(clean_assistant)
            for tc in tool_calls:
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "").strip()
                fn_args = fn.get("arguments")
                if not fn_name:
                    continue
                result = await self.harness.execute(
                    fn_name,
                    fn_args,
                    default_channel_id=channel_id_str,
                )
                tool_msg: dict[str, Any] = {
                    "role": "tool",
                    "tool_name": fn_name,
                    "content": result,
                }
                if tc.get("id"):
                    tool_msg["tool_call_id"] = tc["id"]
                conversation.append(tool_msg)

    async def _seed_channel_history(self, channel: discord.abc.Messageable) -> None:
        """Backfill recent Discord messages into SQLite once so the bot has context on its first turn."""
        try:
            history = [
                m async for m in channel.history(limit=self.behavior.working_memory_messages)
            ]
        except Exception as exc:
            logger.debug("Could not seed history for channel %s: %s", channel.id, exc)
            return

        for m in reversed(history):
            clean = self._clean_content(m)
            if not clean:
                continue
            is_self = self.user is not None and m.author.id == self.user.id
            if m.author.bot and not is_self:
                continue
            reply_to_id = (
                str(m.reference.message_id)
                if m.reference and m.reference.message_id
                else None
            )
            self.db.save_message(
                message_id=str(m.id),
                channel_id=str(channel.id),
                author_id=str(m.author.id),
                author_name=self.settings.bot_name if is_self else m.author.display_name,
                is_bot=is_self,
                content=clean,
                reply_to_id=reply_to_id,
                created_at=m.created_at.timestamp(),
                consolidated=True,
            )

    @staticmethod
    def _compact_old_tool_results(
        conversation: list[dict[str, Any]], *, max_chars: int
    ) -> None:
        """Trim older tool outputs (keeping the newest one intact) if conversation nears num_ctx."""
        def total_chars() -> int:
            return sum(len(str(m.get("content") or "")) for m in conversation)

        if total_chars() <= max_chars:
            return

        # Find all tool-result indices except the very last tool result
        tool_indices = [i for i, m in enumerate(conversation) if m.get("role") == "tool"]
        for idx in tool_indices[:-1]:
            if total_chars() <= max_chars:
                break
            tname = conversation[idx].get("tool_name") or "tool"
            conversation[idx]["content"] = (
                f'{{"ok": true, "note": "earlier {tname} output compacted to fit context window"}}'
            )

    @staticmethod
    def _flatten_tool_messages(conversation: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert assistant tool_calls + tool messages into plain user observations for strict templates."""
        flattened: list[dict[str, Any]] = []
        for msg in conversation:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                calls = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") or {}
                    calls.append(f"{fn.get('name')}({fn.get('arguments')})")
                text = (msg.get("content") or "").strip()
                summary = f"{text}\n[Called tools: {', '.join(calls)}]".strip()
                flattened.append({"role": "assistant", "content": summary})
            elif role == "tool":
                tname = msg.get("tool_name") or msg.get("name") or "tool"
                flattened.append(
                    {
                        "role": "user",
                        "content": f"[Tool result for {tname}]: {msg.get('content', '')}",
                    }
                )
            else:
                flattened.append(msg)
        return flattened

    def _is_channel_allowed(self, channel: discord.abc.GuildChannel | discord.Thread | discord.DMChannel | Any) -> bool:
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

    def _list_accessible_channels(self, *, exclude_channel_id: int) -> list[tuple[str, str]]:
        if not self.allow_all_channels and not self.allowed_channels:
            return []
        channels: list[tuple[str, str]] = []
        for guild in self.guilds:
            me = guild.me
            for ch in guild.text_channels:
                if ch.id == exclude_channel_id:
                    continue
                if not self.allow_all_channels and ch.id not in self.allowed_channels:
                    continue
                if me is not None:
                    perms = ch.permissions_for(me)
                    if not (perms.view_channel and perms.send_messages):
                        continue
                channels.append((str(ch.id), f"#{ch.name} ({guild.name})"))
            for forum in guild.forums:
                if forum.id == exclude_channel_id:
                    continue
                if not self.allow_all_channels and forum.id not in self.allowed_channels:
                    continue
                if me is not None:
                    perms = forum.permissions_for(me)
                    if not perms.view_channel:
                        continue
                channels.append((str(forum.id), f"#{forum.name} [forum] ({guild.name})"))
        return channels

    def _is_directly_addressed(self, message: discord.Message) -> bool:
        if self.user is None:
            return False
        if self.user in message.mentions:
            return True
        if (
            message.reference
            and isinstance(message.reference.resolved, discord.Message)
            and message.reference.resolved.author.id == self.user.id
        ):
            return True
        if self.settings.bot_name.lower() in message.content.lower():
            return True
        return False

    @staticmethod
    def _clean_content(message: discord.Message) -> str:
        content = CUSTOM_EMOJI_RE.sub(r":\2:", message.clean_content).strip()
        extras: list[str] = []
        # Extract forwarded message snapshots (Discord sends these inside the message event)
        for snap in getattr(message, "message_snapshots", None) or []:
            snap_text = (getattr(snap, "content", None) or "").strip()
            if snap_text:
                snap_text = CUSTOM_EMOJI_RE.sub(r":\2:", snap_text)
                if len(snap_text) > 220:
                    snap_text = snap_text[:220] + "…"
                extras.append(f'[forwarded: "{snap_text}"]')
            elif getattr(snap, "attachments", None):
                fnames = ", ".join(a.filename for a in snap.attachments)
                extras.append(f"[forwarded attachment: {fnames}]")
        if message.stickers:
            sticker_names = ", ".join(s.name for s in message.stickers)
            extras.append(f"[sticker: {sticker_names}]")
        if message.attachments:
            names = ", ".join(a.filename for a in message.attachments)
            extras.append(f"[attached: {names}]")
        if extras:
            content = f"{content} {' '.join(extras)}".strip()
        return content

    async def _resolve_references(self, message: discord.Message) -> list[str]:
        """Resolve native replies and pasted Discord message links into compact context snippets."""
        notes: list[str] = []

        # 1. Native Discord reply (skip if it's a forwarded message snapshot)
        if (
            message.reference
            and message.reference.message_id
            and not getattr(message, "message_snapshots", None)
        ):
            ref_id = str(message.reference.message_id)
            ref_author: str | None = None
            ref_text: str | None = None

            if isinstance(message.reference.resolved, discord.Message):
                ref_author = message.reference.resolved.author.display_name
                ref_text = self._clean_content(message.reference.resolved)
            else:
                cached = self.db.get_message(ref_id)
                if cached:
                    ref_author = cached.author_name
                    ref_text = cached.content
                else:
                    try:
                        fetched = await message.channel.fetch_message(int(ref_id))
                        ref_author = fetched.author.display_name
                        ref_text = self._clean_content(fetched)
                    except Exception as exc:
                        logger.debug("Could not fetch replied message %s: %s", ref_id, exc)

            if ref_author and ref_text:
                snippet = " ".join(ref_text.split())
                if len(snippet) > 180:
                    snippet = snippet[:180] + "…"
                notes.append(f'[replying to {ref_author}: "{snippet}"]')

        # 2. Pasted Discord message URLs (max 2 per message, strictly within allowed channels)
        seen_links: set[tuple[str, str]] = set()
        for chan_id_str, msg_id_str in DISCORD_MSG_URL_RE.findall(message.content):
            if len(seen_links) >= 2:
                break
            key = (chan_id_str, msg_id_str)
            if key in seen_links:
                continue
            seen_links.add(key)

            target_ch = await self.harness._resolve_allowed_channel(chan_id_str)
            if target_ch is None:
                continue

            ch_label = getattr(target_ch, "name", "dm")
            cached = self.db.get_message(msg_id_str)
            if cached:
                author = cached.author_name
                text = cached.content
            else:
                try:
                    fetched = await target_ch.fetch_message(int(msg_id_str))
                    author = fetched.author.display_name
                    text = self._clean_content(fetched)
                except Exception as exc:
                    logger.debug("Could not fetch linked message %s/%s: %s", chan_id_str, msg_id_str, exc)
                    continue

            if text:
                snippet = " ".join(text.split())
                if len(snippet) > 200:
                    snippet = snippet[:200] + "…"
                notes.append(f'[linked msg in #{ch_label} by {author}: "{snippet}"]')

        return notes

    @staticmethod
    def _is_image_attachment(attachment: discord.Attachment) -> bool:
        ctype = (attachment.content_type or "").lower()
        if ctype.startswith("image/") and "svg" not in ctype:
            return True
        return attachment.filename.lower().endswith(IMAGE_EXTENSIONS)

    @staticmethod
    def _prepare_image_b64(raw_bytes: bytes, max_dim: int) -> str:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=85)
            return base64.b64encode(out.getvalue()).decode("ascii")

    async def _extract_visuals(self, message: discord.Message) -> list[str]:
        """Collect image attachments, stickers, and custom server emojis as base64 JPEGs."""
        results: list[str] = []
        limit = self.behavior.max_images_per_turn

        # 1. Image attachments
        for att in message.attachments:
            if len(results) >= limit:
                return results
            if not self._is_image_attachment(att):
                continue
            if att.size > self.behavior.max_image_bytes:
                logger.debug("Skipping oversized image %s (%d bytes)", att.filename, att.size)
                continue
            try:
                raw = await att.read()
                b64 = await asyncio.to_thread(
                    self._prepare_image_b64, raw, self.behavior.max_image_dimension
                )
                results.append(b64)
            except Exception as exc:
                logger.warning("Failed to process image attachment %s: %s", att.filename, exc)

        # 2. Discord stickers (skip Lottie JSON animations)
        for sticker in message.stickers:
            if len(results) >= limit:
                return results
            if sticker.format == discord.StickerFormatType.lottie:
                continue
            try:
                raw = await sticker.read()
                b64 = await asyncio.to_thread(
                    self._prepare_image_b64, raw, self.behavior.max_image_dimension
                )
                results.append(b64)
            except Exception as exc:
                logger.warning("Failed to process sticker %s: %s", sticker.name, exc)

        # 3. Custom Discord server emojis (<:name:id> / <a:name:id>)
        seen_emoji_ids: set[str] = set()
        for _, name, emoji_id in CUSTOM_EMOJI_RE.findall(message.content):
            if len(results) >= limit:
                return results
            if emoji_id in seen_emoji_ids:
                continue
            seen_emoji_ids.add(emoji_id)
            url = f"https://cdn.discordapp.com/emojis/{emoji_id}.png?size=128"
            try:
                resp = await self._cdn_client.get(url)
                resp.raise_for_status()
                b64 = await asyncio.to_thread(
                    self._prepare_image_b64, resp.content, self.behavior.max_image_dimension
                )
                results.append(b64)
            except Exception as exc:
                logger.debug("Failed to fetch custom emoji :%s: (%s): %s", name, emoji_id, exc)

        return results


async def run() -> None:
    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    if not settings.discord_token or settings.discord_token == "your_discord_bot_token_here":
        raise RuntimeError("DISCORD_TOKEN is not configured. Copy .env.example to .env and set it.")

    core_config = settings.load_core_config()
    embedder = Embedder(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_path,
    )
    embedding_dim = await embedder.warmup()
    db = MemoryDB(db_path=settings.data_dir / "memory.db", embedding_dim=embedding_dim)
    ollama = OllamaClient(
        base_url=settings.ollama_url,
        model=settings.ollama_model,
        num_ctx=settings.ollama_num_ctx,
        think=settings.parsed_think(),
        timeout=settings.ollama_timeout,
        api_key=settings.ollama_api_key,
    )

    bot = BlackCatBot(
        settings=settings,
        core_config=core_config,
        db=db,
        embedder=embedder,
        ollama=ollama,
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(bot.close()))
        except NotImplementedError:
            # Windows event loops do not support add_signal_handler
            pass

    async with bot:
        await bot.start(settings.discord_token)


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
