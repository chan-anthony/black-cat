from __future__ import annotations

import asyncio
import logging
import signal
import time
from typing import Any

import discord

from .config import CoreConfig, Settings
from .memory import Embedder, MemoryConsolidator, MemoryDB, MemoryRetriever
from .ollama_client import OllamaClient
from .prompt_builder import build_system_prompt, build_turn_prompt

logger = logging.getLogger("black-cat")

ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["ignore", "react", "reply"]},
        "emoji": {"type": ["string", "null"]},
        "target_message_id": {"type": ["string", "null"]},
        "text": {"type": ["string", "null"]},
        "reply_to_message_id": {"type": ["string", "null"]},
    },
    "required": ["action"],
}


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

        self.db = db
        self.embedder = embedder
        self.ollama = ollama
        self.retriever = MemoryRetriever(db=db, embedder=embedder)
        self.consolidator = MemoryConsolidator(
            db=db,
            embedder=embedder,
            ollama=ollama,
            behavior=self.behavior,
            bot_name=settings.bot_name,
        )
        self.system_prompt = build_system_prompt(core_config.core_prompt, settings.bot_name)

        # Per-channel debounce timers and direct-address flags
        self._debounce_tasks: dict[int, asyncio.Task[None]] = {}
        self._pending_direct: dict[int, bool] = {}

    async def setup_hook(self) -> None:
        await self.ollama.health_check()
        self.consolidator.start()

    async def close(self) -> None:
        for task in self._debounce_tasks.values():
            task.cancel()
        self._debounce_tasks.clear()
        await self.consolidator.stop()
        await self.ollama.close()
        self.db.close()
        await super().close()

    async def on_ready(self) -> None:
        logger.info(
            "Logged in as %s (id=%s) | model=%s | allowed_channels=%s",
            self.user,
            self.user.id if self.user else "?",
            self.settings.ollama_model,
            sorted(self.allowed_channels) if self.allowed_channels else "ALL",
        )

    async def on_message(self, message: discord.Message) -> None:
        if self.user is None:
            return
        if message.author.bot or message.author.id == self.user.id:
            return

        is_dm = isinstance(message.channel, discord.DMChannel)
        if not is_dm and self.allowed_channels and message.channel.id not in self.allowed_channels:
            return

        clean_content = self._clean_content(message)
        if not clean_content:
            return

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

        directly_addressed = self._pending_direct.pop(channel_id, False)
        is_dm = isinstance(channel, discord.DMChannel)

        # Cooldown check (bypassed when directly addressed or in DMs)
        last_reply_at = self.db.get_last_bot_reply_at(str(channel_id))
        now = time.time()
        seconds_since_reply = (now - last_reply_at) if last_reply_at > 0 else None
        if (
            not directly_addressed
            and seconds_since_reply is not None
            and seconds_since_reply < self.behavior.channel_cooldown_seconds
        ):
            logger.debug(
                "Channel %s on cooldown (%.1fs < %.1fs); skipping unsolicited check.",
                channel_id,
                seconds_since_reply,
                self.behavior.channel_cooldown_seconds,
            )
            return

        try:
            await self._evaluate_and_act(
                channel=channel,
                is_dm=is_dm,
                directly_addressed=directly_addressed,
                seconds_since_reply=seconds_since_reply,
            )
        except Exception:
            logger.exception("Failed evaluating channel %s", channel_id)

    async def _evaluate_and_act(
        self,
        *,
        channel: discord.abc.Messageable,
        is_dm: bool,
        directly_addressed: bool,
        seconds_since_reply: float | None,
    ) -> None:
        channel_id_str = str(channel.id)
        recent = self.db.get_recent_messages(
            channel_id_str, limit=self.behavior.working_memory_messages
        )
        if not recent:
            return

        participant_ids = [m.author_id for m in recent if not m.is_bot]
        profiles = self.db.get_user_profiles(participant_ids)
        memories = await self.retriever.recall(
            recent, limit=self.behavior.recalled_memories_limit
        )
        self_state = self.db.get_self_state()

        server_name = channel.guild.name if getattr(channel, "guild", None) else "DM"
        channel_name = getattr(channel, "name", "dm")

        user_prompt = build_turn_prompt(
            server_name=server_name,
            channel_name=channel_name,
            is_dm=is_dm,
            directly_addressed=directly_addressed,
            seconds_since_last_reply=seconds_since_reply,
            self_state=self_state,
            profiles=profiles,
            memories=memories,
            recent_messages=recent,
        )

        decision = await self.ollama.chat_json(
            system=self.system_prompt,
            user=user_prompt,
            schema=ACTION_SCHEMA,
            temperature=0.8,
        )
        if not decision:
            return

        action = str(decision.get("action", "ignore")).lower().strip()
        logger.info("Channel %s decision: %s", channel_id_str, action)

        if action == "ignore":
            return

        if action == "react":
            emoji = (decision.get("emoji") or "").strip()
            target_id = decision.get("target_message_id") or recent[-1].id
            if emoji:
                await self._send_reaction(channel, str(target_id), emoji)
            return

        if action == "reply":
            text = (decision.get("text") or "").strip()
            if not text:
                return
            reply_to_id = decision.get("reply_to_message_id")
            # Avoid noisy Discord reply pings when answering the very last message
            if reply_to_id and str(reply_to_id) == recent[-1].id:
                reply_to_id = None
            await self._send_reply(channel, text, reply_to_id)

    async def _send_reaction(
        self,
        channel: discord.abc.Messageable,
        target_message_id: str,
        emoji: str,
    ) -> None:
        try:
            msg = await channel.fetch_message(int(target_message_id))
            await msg.add_reaction(emoji)
        except Exception as exc:
            logger.warning("Could not add reaction '%s' to %s: %s", emoji, target_message_id, exc)

    async def _send_reply(
        self,
        channel: discord.abc.Messageable,
        text: str,
        reply_to_message_id: str | None,
    ) -> None:
        # Simulate natural human typing duration
        typing_secs = max(
            self.behavior.typing_min_seconds,
            min(self.behavior.typing_max_seconds, len(text) / max(1.0, self.behavior.typing_cps)),
        )
        async with channel.typing():
            await asyncio.sleep(typing_secs)

        reference: discord.MessageReference | None = None
        if reply_to_message_id and str(reply_to_message_id).isdigit():
            reference = discord.MessageReference(
                message_id=int(reply_to_message_id),
                channel_id=channel.id,
                fail_if_not_exists=False,
            )

        # Discord hard limit is 2000 chars
        sent = await channel.send(content=text[:2000], reference=reference)
        now = time.time()
        self.db.save_message(
            message_id=str(sent.id),
            channel_id=str(channel.id),
            author_id=str(self.user.id) if self.user else "bot",
            author_name=self.settings.bot_name,
            is_bot=True,
            content=sent.content,
            reply_to_id=str(reply_to_message_id) if reply_to_message_id else None,
            created_at=now,
        )
        self.db.update_last_bot_reply_at(str(channel.id), now)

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
        content = message.clean_content.strip()
        if message.attachments:
            names = ", ".join(a.filename for a in message.attachments)
            attachment_note = f"[attached: {names}]"
            content = f"{content} {attachment_note}".strip()
        return content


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
