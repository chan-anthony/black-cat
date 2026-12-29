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
from .tools import TOOL_DEFINITIONS, ToolHarness, get_tool_definitions

logger = logging.getLogger("black-cat")

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
CUSTOM_EMOJI_RE = re.compile(r"<(a?):([a-zA-Z0-9_]+):(\d+)>")
DISCORD_MSG_URL_RE = re.compile(
    r"https?://(?:ptb\.|canary\.)?discord(?:app)?\.com/channels/(?:\d+|@me)/(\d+)/(\d+)"
)
MAX_EMOJI_CACHE = 128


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
        self.behavior = core_config.behavior
        self.allowed_channels = settings.parsed_allowed_channels()
        self.allow_all_channels = settings.allow_all_channels
        self.allowed_dm_users = settings.parsed_allowed_dm_users()
        self.debug_fallback_channel_id = settings.parsed_debug_fallback_channel_id()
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
            allowed_dm_users=self.allowed_dm_users,
            debug_fallback_channel_id=self.debug_fallback_channel_id,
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

        self._debounce_tasks: dict[int, asyncio.Task[None]] = {}
        self._active_eval_tasks: set[asyncio.Task[None]] = set()
        self._channel_locks: dict[int, asyncio.Lock] = {}
        self._pending_direct: dict[int, bool] = {}
        self._pending_images: dict[int, list[tuple[str, str]]] = {}
        self._seeded_channels: set[int] = set()
        self._emoji_cache: dict[str, str] = {}
        self._cdn_client = httpx.AsyncClient(timeout=httpx.Timeout(10.0))

        self._followup_task: asyncio.Task[None] | None = None
        self._status_task: asyncio.Task[None] | None = None
        self._current_status: discord.Status | None = None
        self._closing = False
        self._stop_event = asyncio.Event()

    async def setup_hook(self) -> None:
        await self.ollama.health_check()
        self.consolidator.start()
        self._followup_task = asyncio.create_task(self._followup_loop(), name="followup-poller")
        self._status_task = asyncio.create_task(self._status_loop(), name="ollama-status-poller")

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._stop_event.set()
        tasks = [
            t
            for t in (
                self._followup_task,
                self._status_task,
                *self._debounce_tasks.values(),
                *self._active_eval_tasks,
            )
            if t is not None
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._debounce_tasks.clear()
        self._active_eval_tasks.clear()
        await self.consolidator.stop()
        await self._cdn_client.aclose()
        await self.ollama.close()
        self.db.close()
        await super().close()

    async def _sync_presence(self) -> discord.Status:
        loaded = await self.ollama.is_model_loaded()
        target = discord.Status.online if loaded else discord.Status.idle
        if target != self._current_status:
            await self.change_presence(status=target)
            self._current_status = target
            logger.debug(
                "Discord status set to %s (model '%s' %s in Ollama)",
                target.name,
                self.settings.ollama_model,
                "mounted" if loaded else "not mounted",
            )
        return target

    async def _status_loop(self) -> None:
        await self.wait_until_ready()
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self.behavior.status_poll_seconds
                )
                break
            except asyncio.TimeoutError:
                pass
            try:
                await self._sync_presence()
            except Exception:
                logger.exception("Error while syncing Discord presence with Ollama")

    async def on_ready(self) -> None:
        channels_summary = (
            "ALL"
            if self.allow_all_channels
            else (sorted(self.allowed_channels) if self.allowed_channels else "NONE")
        )
        dms_summary = sorted(self.allowed_dm_users) if self.allowed_dm_users else "NONE"
        logger.info(
            "Logged in as %s (id=%s) | model=%s | allowed_channels=%s | allowed_dms=%s | debug_fallback_channel=%s",
            self.user,
            self.user.id if self.user else "?",
            self.settings.ollama_model,
            channels_summary,
            dms_summary,
            self.debug_fallback_channel_id if self.debug_fallback_channel_id is not None else "NONE",
        )
        if not self.allow_all_channels and not self.allowed_channels:
            logger.warning(
                "No guild channels are enabled (ALLOWED_CHANNEL_IDS is empty and ALLOW_ALL_CHANNELS=false)."
            )
        self._current_status = None
        try:
            await self._sync_presence()
        except Exception:
            logger.exception("Failed to set initial Discord presence")

    async def on_message(self, message: discord.Message) -> None:
        if self.user is None or message.author.id == self.user.id:
            return
        if not self.harness._is_channel_allowed(message.channel, author_id=message.author.id):
            return

        is_external_bot = bool(message.author.bot or message.webhook_id is not None)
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
        created_at = (
            message.created_at.timestamp()
            if getattr(message, "created_at", None) is not None
            else time.time()
        )
        self.db.save_message(
            message_id=str(message.id),
            channel_id=str(message.channel.id),
            author_id=str(message.author.id),
            author_name=message.author.display_name,
            is_bot=False,
            is_external_bot=is_external_bot,
            content=clean_content,
            reply_to_id=reply_to_id,
            created_at=created_at,
        )

        # Save external bot/webhook messages for context & consolidation, but never wake up to reply to them
        if is_external_bot:
            return

        channel_id = message.channel.id
        if isinstance(message.channel, discord.DMChannel) or self._is_directly_addressed(message):
            self._pending_direct[channel_id] = True

        extracted = await self._extract_visuals(message)
        if extracted:
            buf = self._pending_images.setdefault(channel_id, [])
            buf.extend((str(message.id), img_b64) for img_b64 in extracted)
            if len(buf) > self.behavior.max_images_per_turn:
                self._pending_images[channel_id] = buf[-self.behavior.max_images_per_turn :]

        # Reset only the debounce timer (never cancels an already-running agent loop)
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
        is_dm = isinstance(channel, discord.DMChannel)

        continuing = self._is_continuing_conversation(str(channel_id))
        last_reply_at = self.db.get_last_bot_reply_at(str(channel_id))
        seconds_since_reply = (time.time() - last_reply_at) if last_reply_at > 0 else None

        if (
            not directly_addressed
            and not continuing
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

        pending_images = self._pending_images.pop(channel_id, [])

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
        recent = [
            m
            for m in self.db.get_recent_messages(channel_id, limit=8)
            if not m.is_external_bot
        ]
        if not recent:
            return False
        if recent[-1].is_bot:
            return True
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
                for item in self.db.get_due_followups():
                    channel = await self.harness._resolve_allowed_channel(item.channel_id)
                    if channel is None:
                        self.db.mark_followup_done(item.id)
                        continue
                    last_reply_at = self.db.get_last_bot_reply_at(item.channel_id)
                    since = (time.time() - last_reply_at) if last_reply_at > 0 else None
                    logger.info(
                        "Waking up for scheduled follow-up #%d in channel %s: %s",
                        item.id,
                        item.channel_id,
                        item.note,
                    )
                    lock = self._channel_locks.setdefault(channel.id, asyncio.Lock())
                    async with lock:
                        responded = await self._run_agent_loop(
                            channel=channel,
                            is_dm=isinstance(channel, discord.DMChannel),
                            directly_addressed=False,
                            seconds_since_reply=since,
                            pending_images=[],
                            followup_note=item.note,
                            active_followup_id=item.id,
                        )
                    if responded or (time.time() - item.due_at > 3600.0):
                        self.db.mark_followup_done(item.id)
                    else:
                        logger.warning(
                            "Follow-up #%d did not receive an Ollama response; will retry on next poll.",
                            item.id,
                        )
            except Exception:
                logger.exception("Error in scheduled follow-up poller")

    async def _call_ollama_step(
        self,
        *,
        channel: discord.abc.Messageable,
        conversation: list[dict[str, Any]],
        show_typing: bool,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        active_tools = tools if tools is not None else TOOL_DEFINITIONS
        if show_typing and ToolHarness._can_send_messages(channel):
            try:
                async with channel.typing():
                    return await self.ollama.chat_with_tools(
                        messages=conversation, tools=active_tools, temperature=0.8
                    )
            except discord.Forbidden:
                pass
        return await self.ollama.chat_with_tools(
            messages=conversation, tools=active_tools, temperature=0.8
        )

    async def _run_agent_loop(
        self,
        *,
        channel: discord.abc.Messageable,
        is_dm: bool,
        directly_addressed: bool,
        seconds_since_reply: float | None,
        pending_images: list[tuple[str, str]],
        followup_note: str | None = None,
        active_followup_id: int | None = None,
    ) -> bool:
        channel_id_str = str(channel.id)
        recent = self.db.get_recent_messages(channel_id_str, limit=self.behavior.working_memory_messages)
        if channel.id not in self._seeded_channels and len(recent) < self.behavior.working_memory_messages:
            self._seeded_channels.add(channel.id)
            await self._seed_channel_history(channel)
            recent = self.db.get_recent_messages(channel_id_str, limit=self.behavior.working_memory_messages)
        if not recent and not followup_note:
            return False

        profiles = self.db.get_user_profiles(
            m.author_id for m in recent if not m.is_bot and not m.is_external_bot
        )
        memories = await self.retriever.recall(recent, limit=self.behavior.recalled_memories_limit)
        self_state = self.db.get_self_state()
        last_reaction_at = self.db.get_last_bot_reaction_at(channel_id_str)
        seconds_since_last_reaction = (time.time() - last_reaction_at) if last_reaction_at > 0 else None
        recent_thoughts = self.db.get_recent_internal_thoughts(channel_id_str, limit=5)
        pending_followups = self.db.get_pending_followups(channel_id_str, limit=10)
        if active_followup_id is not None:
            pending_followups = [f for f in pending_followups if f.id != active_followup_id]

        guild = getattr(channel, "guild", None)
        server_name = guild.name if guild else "DM"
        channel_name = (
            f"{channel.parent.name} > {channel.name}"
            if isinstance(channel, discord.Thread) and channel.parent is not None
            else getattr(channel, "name", "dm")
        )

        user_prompt = build_turn_prompt(
            server_name=server_name,
            channel_id=channel_id_str,
            channel_name=channel_name,
            is_dm=is_dm,
            directly_addressed=directly_addressed,
            seconds_since_last_reply=seconds_since_reply,
            seconds_since_last_reaction=seconds_since_last_reaction,
            accessible_channels=self._list_accessible_channels(exclude_channel_id=channel.id),
            self_state=self_state,
            profiles=profiles,
            memories=memories,
            recent_messages=recent,
            recent_thoughts=recent_thoughts,
            pending_followups=pending_followups,
            tz=self.tz,
            image_message_ids=[mid for mid, _ in pending_images] or None,
            followup_note=followup_note,
        )

        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if pending_images:
            user_msg["images"] = [b64 for _, b64 in pending_images]

        conversation: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            user_msg,
        ]
        max_conv_chars = max(6000, int(self.settings.ollama_num_ctx * 2.2))

        is_unsolicited = not directly_addressed and not is_dm and not followup_note
        turn_tools = get_tool_definitions(unsolicited=is_unsolicited)
        decision_debug = bool(getattr(self.settings, "decision_debug", False))

        if followup_note:
            turn_mode = "followup"
        elif is_dm:
            turn_mode = "dm"
        elif directly_addressed:
            turn_mode = "direct"
        else:
            turn_mode = "unsolicited"

        if recent:
            latest = recent[-1]
            latest_preview = " ".join(latest.content.split())
            if len(latest_preview) > 80:
                latest_preview = latest_preview[:80] + "…"
            trigger_label = f"msg={latest.id} {latest.author_name}: {latest_preview}"
        else:
            trigger_label = f"followup: {(followup_note or '')[:80]}"

        logger.info(
            "==================== [TURN START] #%s (%s) | mode=%s | %s ====================",
            channel_name,
            channel_id_str,
            turn_mode,
            trigger_label,
        )

        if decision_debug:
            tool_names = [t["function"]["name"] for t in turn_tools]
            logger.info(
                "[DECISION] channel=%s (#%s) mode=%s | since_reply=%s | since_reaction=%s | images=%d | tools=%s",
                channel_id_str,
                channel_name,
                turn_mode,
                f"{seconds_since_reply:.1f}s" if seconds_since_reply is not None else "never",
                f"{seconds_since_last_reaction:.1f}s" if seconds_since_last_reaction is not None else "never",
                len(pending_images),
                tool_names,
            )
            logger.info("[DECISION] prompt:\n%s", user_prompt)

        acted = False
        responded = False
        try:
            for step in range(self.behavior.max_tool_steps):
                self._compact_old_tool_results(conversation, max_chars=max_conv_chars)
                assistant_msg = await self._call_ollama_step(
                    channel=channel,
                    conversation=conversation,
                    show_typing=(step == 0 and directly_addressed),
                    tools=turn_tools,
                )
                if assistant_msg is None and step > 0 and any(m.get("role") == "tool" for m in conversation):
                    logger.warning("Retrying step %d with user-formatted tool observations.", step + 1)
                    conversation = self._flatten_tool_messages(conversation)
                    assistant_msg = await self._call_ollama_step(
                        channel=channel,
                        conversation=conversation,
                        show_typing=False,
                        tools=turn_tools,
                    )
                if not assistant_msg:
                    break
                responded = True

                tool_calls = assistant_msg.get("tool_calls") or []
                thinking = str(assistant_msg.get("thinking") or "").strip()
                call_names = [
                    str((tc.get("function") or {}).get("name") or "")
                    for tc in tool_calls
                ]
                if decision_debug:
                    content_preview = str(assistant_msg.get("content") or "").strip()
                    logger.info(
                        "--- [DECISION] step=%d | tool_calls=%s | has_content=%s | has_thinking=%s ---",
                        step + 1,
                        call_names,
                        bool(content_preview),
                        bool(thinking),
                    )
                    if thinking:
                        logger.info("--- [THINKING] step %d ---\n%s", step + 1, thinking)
                    if content_preview:
                        logger.info("[DECISION] step=%d content: %s", step + 1, content_preview[:400])
                else:
                    if thinking:
                        logger.info("--- [THINKING] step %d ---\n%s", step + 1, thinking)
                    if tool_calls:
                        logger.info("--- [TOOLS] step %d: %s ---", step + 1, call_names)

                if not tool_calls:
                    plain_text = str(assistant_msg.get("content") or "").strip()
                    if not acted and plain_text and (directly_addressed or is_dm):
                        await self.harness.execute(
                            "send_message",
                            {"channel_id": channel_id_str, "text": plain_text},
                            default_channel_id=channel_id_str,
                        )
                        logger.info("Channel %s sent plain-text reply after %d step(s)", channel_id_str, step)
                    else:
                        raw_reason = " ".join(plain_text.split())
                        if not acted and raw_reason:
                            self.db.save_internal_thought(channel_id=channel_id_str, thought=raw_reason)
                        reason = (raw_reason[:200] + "…") if len(raw_reason) > 200 else (raw_reason or "(no reason given)")
                        if step == 0:
                            logger.info("Channel %s stayed silent: %s", channel_id_str, reason)
                        else:
                            logger.info("Channel %s finished after %d step(s): %s", channel_id_str, step, reason)
                    break

                conversation.append(
                    {
                        "role": "assistant",
                        "content": assistant_msg.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )
                ignored_reason: str | None = None
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "").strip()
                    if not fn_name:
                        continue
                    if fn_name == "ignore":
                        parsed = self.harness._parse_args(fn.get("arguments"))
                        raw_reason = " ".join(str(parsed.get("reason") or "").split())
                        if raw_reason:
                            self.db.save_internal_thought(channel_id=channel_id_str, thought=raw_reason)
                        ignored_reason = (
                            (raw_reason[:200] + "…") if len(raw_reason) > 200 else (raw_reason or "(no reason given)")
                        )
                        continue
                    result = await self.harness.execute(
                        fn_name, fn.get("arguments"), default_channel_id=channel_id_str
                    )
                    if decision_debug:
                        result_preview = result if len(result) <= 400 else result[:400] + "…"
                        logger.info("[DECISION] step=%d tool_result(%s): %s", step + 1, fn_name, result_preview)
                    if fn_name in ("send_message", "add_reaction") and '"ok": true' in result:
                        acted = True
                    tool_msg: dict[str, Any] = {"role": "tool", "tool_name": fn_name, "content": result}
                    if tc.get("id"):
                        tool_msg["tool_call_id"] = tc["id"]
                    conversation.append(tool_msg)

                if ignored_reason is not None:
                    if step == 0:
                        logger.info("Channel %s ignored: %s", channel_id_str, ignored_reason)
                    else:
                        logger.info("Channel %s ignored after %d step(s): %s", channel_id_str, step, ignored_reason)
                    break
        finally:
            logger.info(
                "==================== [TURN END] #%s (%s) ====================",
                channel_name,
                channel_id_str,
            )
        return responded

    async def _seed_channel_history(self, channel: discord.abc.Messageable) -> None:
        """Backfill recent Discord messages into SQLite in a single transaction."""
        try:
            history = [m async for m in channel.history(limit=self.behavior.working_memory_messages)]
        except Exception as exc:
            logger.debug("Could not seed history for channel %s: %s", channel.id, exc)
            return

        saved = False
        for m in reversed(history):
            clean = self._clean_content(m)
            if not clean:
                continue
            is_self = self.user is not None and m.author.id == self.user.id
            is_external_bot = (not is_self) and bool(
                m.author.bot or getattr(m, "webhook_id", None) is not None
            )
            reply_to_id = str(m.reference.message_id) if m.reference and m.reference.message_id else None
            self.db.save_message(
                message_id=str(m.id),
                channel_id=str(channel.id),
                author_id=str(m.author.id),
                author_name=self.settings.bot_name if is_self else m.author.display_name,
                is_bot=is_self,
                is_external_bot=is_external_bot,
                content=clean,
                reply_to_id=reply_to_id,
                created_at=m.created_at.timestamp(),
                consolidated=True,
                commit=False,
            )
            saved = True
        if saved:
            self.db.conn.commit()

    @staticmethod
    def _compact_old_tool_results(conversation: list[dict[str, Any]], *, max_chars: int) -> None:
        """Trim older tool outputs (keeping the newest one intact) if conversation nears num_ctx."""
        total = sum(len(str(m.get("content") or "")) for m in conversation)
        if total <= max_chars:
            return

        tool_indices = [i for i, m in enumerate(conversation) if m.get("role") == "tool"]
        for idx in tool_indices[:-1]:
            if total <= max_chars:
                break
            old_len = len(str(conversation[idx].get("content") or ""))
            tname = conversation[idx].get("tool_name") or "tool"
            replacement = f'{{"ok": true, "note": "earlier {tname} output compacted to fit context window"}}'
            conversation[idx]["content"] = replacement
            total -= old_len - len(replacement)

    @staticmethod
    def _flatten_tool_messages(conversation: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert assistant tool_calls + tool messages into plain user observations for strict templates."""
        flattened: list[dict[str, Any]] = []
        for msg in conversation:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                calls = [
                    f"{(tc.get('function') or {}).get('name')}({(tc.get('function') or {}).get('arguments')})"
                    for tc in msg["tool_calls"]
                ]
                text = (msg.get("content") or "").strip()
                flattened.append({"role": "assistant", "content": f"{text}\n[Called tools: {', '.join(calls)}]".strip()})
            elif role == "tool":
                tname = msg.get("tool_name") or msg.get("name") or "tool"
                flattened.append({"role": "user", "content": f"[Tool result for {tname}]: {msg.get('content', '')}"})
            else:
                flattened.append(msg)
        return flattened

    def _list_accessible_channels(self, *, exclude_channel_id: int) -> list[tuple[str, str]]:
        if not self.allow_all_channels and not self.allowed_channels:
            return []
        channels: list[tuple[str, str]] = []
        for guild in self.guilds:
            me = guild.me
            for ch in guild.text_channels:
                if ch.id == exclude_channel_id or not self.harness._is_channel_allowed(ch):
                    continue
                readonly_suffix = ""
                if me is not None:
                    perms = ch.permissions_for(me)
                    if not perms.view_channel:
                        continue
                    if not perms.send_messages and self.debug_fallback_channel_id is None:
                        readonly_suffix = " [read-only]"
                channels.append((str(ch.id), f"#{ch.name}{readonly_suffix} ({guild.name})"))
            for forum in guild.forums:
                if forum.id == exclude_channel_id or not self.harness._is_channel_allowed(forum):
                    continue
                if me is not None and not forum.permissions_for(me).view_channel:
                    continue
                channels.append((str(forum.id), f"#{forum.name} [forum] ({guild.name})"))
        return channels

    def _is_directly_addressed(self, message: discord.Message) -> bool:
        if self.user is None:
            return False
        if self.user in message.mentions:
            return True
        if message.reference:
            if (
                isinstance(message.reference.resolved, discord.Message)
                and message.reference.resolved.author.id == self.user.id
            ):
                return True
            if message.reference.message_id and not isinstance(message.reference.resolved, discord.Message):
                cached = self.db.get_message(str(message.reference.message_id))
                if cached is not None and cached.is_bot:
                    return True
        return self.settings.bot_name.lower() in message.content.lower()

    @staticmethod
    def _clean_content(message: discord.Message) -> str:
        content = CUSTOM_EMOJI_RE.sub(r":\2:", message.clean_content).strip()
        extras: list[str] = []
        for snap in getattr(message, "message_snapshots", None) or []:
            snap_text = (getattr(snap, "content", None) or "").strip()
            if snap_text:
                snap_text = CUSTOM_EMOJI_RE.sub(r":\2:", snap_text)
                extras.append(f'[forwarded: "{snap_text if len(snap_text) <= 220 else snap_text[:220] + "…"}"]')
            elif getattr(snap, "attachments", None):
                extras.append(f"[forwarded attachment: {', '.join(a.filename for a in snap.attachments)}]")
        if message.stickers:
            extras.append(f"[sticker: {', '.join(s.name for s in message.stickers)}]")
        if message.attachments:
            extras.append(f"[attached: {', '.join(a.filename for a in message.attachments)}]")
        for embed in (getattr(message, "embeds", None) or [])[:3]:
            parts: list[str] = []
            title = (getattr(embed, "title", None) or "").strip()
            desc = (getattr(embed, "description", None) or "").strip()
            if title:
                parts.append(title)
            if desc:
                parts.append(desc)
            for field in (getattr(embed, "fields", None) or [])[:6]:
                fname = (getattr(field, "name", None) or "").strip()
                fval = (getattr(field, "value", None) or "").strip()
                if fname and fval:
                    parts.append(f"{fname}: {fval}")
                elif fval:
                    parts.append(fval)
            if parts:
                embed_text = " ".join(" | ".join(parts).split())
                embed_text = CUSTOM_EMOJI_RE.sub(r":\2:", embed_text)
                if len(embed_text) > 360:
                    embed_text = embed_text[:360] + "…"
                extras.append(f"[embed: {embed_text}]")
        return f"{content} {' '.join(extras)}".strip() if extras else content

    async def _lookup_message_snippet(
        self, channel: discord.abc.Messageable, message_id: str, max_len: int
    ) -> tuple[str, str] | None:
        cached = self.db.get_message(message_id)
        if cached:
            author, text = cached.author_name, cached.content
        else:
            try:
                fetched = await channel.fetch_message(int(message_id))
                author, text = fetched.author.display_name, self._clean_content(fetched)
            except Exception as exc:
                logger.debug("Could not fetch referenced message %s: %s", message_id, exc)
                return None
        if not text:
            return None
        snippet = " ".join(text.split())
        return author, (snippet if len(snippet) <= max_len else snippet[:max_len] + "…")

    async def _resolve_references(self, message: discord.Message) -> list[str]:
        """Resolve native replies and pasted Discord message links into compact context snippets."""
        notes: list[str] = []

        if (
            message.reference
            and message.reference.message_id
            and not getattr(message, "message_snapshots", None)
        ):
            if isinstance(message.reference.resolved, discord.Message):
                raw_text = self._clean_content(message.reference.resolved)
                if raw_text:
                    snippet = " ".join(raw_text.split())
                    snippet = snippet if len(snippet) <= 180 else snippet[:180] + "…"
                    notes.append(f'[replying to {message.reference.resolved.author.display_name}: "{snippet}"]')
            else:
                res = await self._lookup_message_snippet(
                    message.channel, str(message.reference.message_id), max_len=180
                )
                if res:
                    notes.append(f'[replying to {res[0]}: "{res[1]}"]')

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
            res = await self._lookup_message_snippet(target_ch, msg_id_str, max_len=200)
            if res:
                ch_label = getattr(target_ch, "name", "dm")
                notes.append(f'[linked msg in #{ch_label} by {res[0]}: "{res[1]}"]')

        return notes

    @staticmethod
    def _is_image_attachment(attachment: discord.Attachment) -> bool:
        ctype = (attachment.content_type or "").lower()
        return (ctype.startswith("image/") and "svg" not in ctype) or attachment.filename.lower().endswith(
            IMAGE_EXTENSIONS
        )

    @staticmethod
    def _prepare_image_b64(raw_bytes: bytes, max_dim: int) -> str:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
            if has_alpha:
                rgba = img.convert("RGBA")
                rgba.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                rgb = Image.new("RGB", rgba.size, (49, 51, 56))
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = img.convert("RGB")
                rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=85)
            return base64.b64encode(out.getvalue()).decode("ascii")

    async def _extract_visuals(self, message: discord.Message) -> list[str]:
        """Collect image attachments, stickers, and custom server emojis as base64 JPEGs."""
        results: list[str] = []
        limit = self.behavior.max_images_per_turn
        max_dim = self.behavior.max_image_dimension

        for att in message.attachments:
            if len(results) >= limit:
                return results
            if not self._is_image_attachment(att) or att.size > self.behavior.max_image_bytes:
                continue
            try:
                raw = await att.read()
                results.append(await asyncio.to_thread(self._prepare_image_b64, raw, max_dim))
            except Exception as exc:
                logger.warning("Failed to process image attachment %s: %s", att.filename, exc)

        for sticker in message.stickers:
            if len(results) >= limit:
                return results
            if sticker.format == discord.StickerFormatType.lottie:
                continue
            try:
                raw = await sticker.read()
                results.append(await asyncio.to_thread(self._prepare_image_b64, raw, max_dim))
            except Exception as exc:
                logger.warning("Failed to process sticker %s: %s", sticker.name, exc)

        seen_emoji_ids: set[str] = set()
        for _, name, emoji_id in CUSTOM_EMOJI_RE.findall(message.content):
            if len(results) >= limit:
                return results
            if emoji_id in seen_emoji_ids:
                continue
            seen_emoji_ids.add(emoji_id)
            cached = self._emoji_cache.get(emoji_id)
            if cached is not None:
                results.append(cached)
                continue
            try:
                resp = await self._cdn_client.get(f"https://cdn.discordapp.com/emojis/{emoji_id}.png?size=128")
                resp.raise_for_status()
                b64 = await asyncio.to_thread(self._prepare_image_b64, resp.content, max_dim)
                if len(self._emoji_cache) >= MAX_EMOJI_CACHE:
                    self._emoji_cache.pop(next(iter(self._emoji_cache)))
                self._emoji_cache[emoji_id] = b64
                results.append(b64)
            except Exception as exc:
                logger.debug("Failed to fetch custom emoji :%s: (%s): %s", name, emoji_id, exc)

        return results


async def _reindex_memory_vectors(db: MemoryDB, embedder: Embedder, batch_size: int = 64) -> int:
    """Rebuild sqlite-vec vectors from existing memories when embedding dimension changes."""
    rows = db.get_all_memories_for_reindex()
    pairs: list[tuple[int, list[float]]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        embeddings = await embedder.embed_batch([content for _, content in batch])
        for (mem_id, _), emb in zip(batch, embeddings):
            pairs.append((mem_id, emb))
    return db.rebuild_memory_vectors(pairs)


async def run() -> None:
    settings = Settings()
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    if log_level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)

    if not settings.discord_token or settings.discord_token == "your_discord_bot_token_here":
        raise RuntimeError("DISCORD_TOKEN is not configured. Copy .env.example to .env and set it.")

    core_config = settings.load_core_config()
    embedder = Embedder(model_name=settings.embedding_model, cache_dir=settings.fastembed_cache_path)
    embedding_dim = await embedder.warmup()
    db = MemoryDB(db_path=settings.data_dir / "memory.db", embedding_dim=embedding_dim)
    if db.needs_vector_reindex:
        logger.info(
            "Embedding dimension changed to %d; auto-reindexing existing memories...",
            embedding_dim,
        )
        reindexed = await _reindex_memory_vectors(db, embedder)
        logger.info("Reindexed %d memory vector(s) to dim=%d.", reindexed, embedding_dim)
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
