<p align="center">
  <img src="assets/logo.jpg" width="160" alt="Black Cat Logo" />
</p>

<h1 align="center">Black Cat</h1>

<p align="center">
  <strong>A human-like, self-evolving Discord chat entity powered by a single Ollama model and <code>sqlite-vec</code>.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Compose" />
  <img src="https://img.shields.io/badge/LLM-Ollama-000000?style=flat-square" alt="Ollama" />
  <img src="https://img.shields.io/badge/Memory-sqlite--vec-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="sqlite-vec" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License" />
</p>

---

## Why Black Cat?

Most Discord AI bots feel like customer-support chatbots: you send 1 message, they reply with 1 polite essay, and they forget who you are tomorrow.

**Black Cat is built to feel like a real person hanging out in your Discord server:**
- It knows it exists **strictly inside Discord chat** (no fake `*walks away*` roleplay, no robotic *"How can I help you today?"*).
- It **reads, forms private thoughts, and remembers** even when it stays silent.
- It decides **on its own**—with a human-like bar for speaking or reacting—whether to stay quiet, leave room for others, drop an emoji reaction, send multiple short messages, check another channel, or follow up later.
- Its personality isn't hardcoded—it **evolves organically** from your server's conversations, jokes, and relationships.

### Design Direction: Let the LLM Think

The main direction of this project is to **avoid hardcoding rigid rules, heuristics, or scripted behaviors**, and instead **let the LLM think** while every other mechanism exists simply to **facilitate the LLM's perception, memory, and actions**:

- **Context & senses over hard rules:** Rather than micromanaging when the bot may speak or react with brittle code, the runtime surfaces lightweight social context (when it last spoke or reacted, how fresh the latest message is, recent private thoughts, profiles, and memories) and lets the model weigh the room itself.
- **Tools as clean action primitives:** Tools (`send_message`, `add_reaction`, `read_channel`, `search_memory`, `schedule_followup`, `edit_followup`, `cancel_followup`, `save_image_note`, `ignore`) give the model agency without forcing a 1-message-in / 1-message-out loop.
- **Minimal guardrails:** Code-level constraints stay intentionally thin (channel allowlists, basic burst debouncing/cooldown, and keeping silent thoughts private) so behavior emerges from the model's reasoning and evolving self-state.

---

## Key Features

| Feature | What It Does |
| --- | --- |
| **Bare-Bones DNA + Evolving Personality** | Starts from a minimal immutable core prompt (`config/core.yaml`). Mood shifts per conversation, while speaking style, interests, opinions, and server vibe evolve gradually in SQLite (`self_state` + versioned history). |
| **Agent + Tool Harness** | Powered by native Ollama tool calling—not locked into 1-message-in / 1-message-out. The model freely combines `send_message`, `add_reaction`, `read_channel` (with pagination + Discord jump URLs), `search_memory`, `schedule_followup` / `edit_followup` / `cancel_followup`, `save_image_note`, and `ignore` (which persists its private thought without posting to Discord). |
| **Human-Like Memory & Private Thoughts** | Working memory (recent chat + recent private thoughts + reaction/freshness context), structured per-user profiles (facts + relationship notes + affinity), and long-term episodic vector search (`sqlite-vec`) re-ranked by similarity, recency decay, and importance—all in **one local `memory.db` file**. |
| **Native Vision** | Sees Discord image attachments (`png`, `jpg`, `webp`, `gif`), raster stickers, and custom server emojis—and remembers what was shown in future conversations. |
| **Single Remote Ollama Model** | Runs on one Ollama model hosted on another PC (`OLLAMA_URL`), with tunable `OLLAMA_THINK` (`false` / `low` / `medium` / `high`). Embeddings run locally on CPU (`fastembed`) so your GPU stays 100% dedicated to Ollama. |
| **Zero-Infra Docker Compose** | One lightweight container, zero external databases. `./data/memory.db` persists safely across rebuilds and restarts. |

---

## How It Works

```text
Discord Event (message / image / sticker / custom emoji)   OR   Scheduled Follow-Up
        │
        ▼
  1. Log & Visuals    ──► Always saves message to SQLite; resizes attached visuals
        │
        ▼
  2. Debounce (1.5s)  ──► Batches rapid-fire bursts; respects channel cooldowns
        │
        ▼
  3. Recall Context   ──► Core DNA + Evolving Self + Social Timing + Private Thoughts +
                          User Profiles + Top-5 Memories
        │
        ▼
  4. Agent Tool Loop  ──► Remote Ollama (`muse-glimmer-1.5:30b`) thinks & acts freely:
                          • send_message (multi-bubble or another allowed channel)
                          • add_reaction (selective, tracks last reaction time)
                          • read_channel (paginated + jump URLs)
                          • search_memory (`sqlite-vec`)
                          • schedule_followup / edit_followup / cancel_followup (persisted delayed wakeups)
                          • save_image_note (visual memory)
                          • ignore (stay silent & save private thought to memory)

  ── Background (after 4 min of silence) ────────────────────────────────────────
  5. Idle Consolidator ──► Reads chat + private thoughts → Extracts memories →
                           Updates user profiles & mood → Periodically evolves self-state
```

---

## Quick Start

### 1. Create a Discord Bot
1. Open the [Discord Developer Portal](https://discord.com/developers/applications) → create an app → **Bot**.
2. Enable **Message Content Intent** and **Server Members Intent**, then copy your **Bot Token**.
3. Under **OAuth2 → URL Generator**, select `bot` with permissions:
   `View Channels`, `Send Messages`, `Read Message History`, `Add Reactions`.
4. Invite the bot to your server.

### 2. Configure `.env`
```bash
cp .env.example .env
```

Edit `.env` with your Discord token and remote Ollama PC URL:
```env
DISCORD_TOKEN=your_discord_bot_token_here
OLLAMA_URL=http://192.168.1.100:11434
OLLAMA_MODEL=muse-glimmer-1.5:30b
OLLAMA_NUM_CTX=16384
OLLAMA_THINK=medium
BOT_NAME=Black Cat
ALLOWED_CHANNEL_IDS=123456789012345678
```

### 3. Run with Docker Compose
```bash
docker compose up -d --build
docker compose logs -f black-cat
```

> **Memory persistence:** All memories, user profiles, and personality history live in `./data/memory.db` on your host machine—nothing is lost when you rebuild or restart the container.

---

## Remote Ollama Performance Tips

On the PC running Ollama (e.g., dual GPU or dedicated workstation):
1. Expose Ollama to your LAN: `OLLAMA_HOST=0.0.0.0:11434`
2. Keep the model hot and maximize GPU speed:
   ```env
   OLLAMA_KEEP_ALIVE=-1
   OLLAMA_FLASH_ATTENTION=1
   OLLAMA_KV_CACHE_TYPE=q8_0
   ```
3. Tune `OLLAMA_THINK` in `.env` (`muse-glimmer-1.5:30b` defaults to `xhigh` if unset):
   - **`low`** *(recommended)* — fast replies while keeping strong tool-calling and character consistency.
   - **`false`** — fastest possible, disables thinking completely.

---

## Configuration

### Environment Variables (`.env`)
| Variable | Default | Description |
| --- | --- | --- |
| `DISCORD_TOKEN` | *(required)* | Discord bot token |
| `OLLAMA_URL` | `http://localhost:11434` | Remote Ollama server URL |
| `OLLAMA_MODEL` | `muse-glimmer-1.5:30b` | Ollama model name |
| `OLLAMA_NUM_CTX` | `16384` | Context window (`8192` for faster prefill on smaller GPUs; `16384` recommended with `q8_0` KV cache) |
| `OLLAMA_THINK` | `medium` | Thinking level: `false`, `low`, `medium`, `high`, `xhigh` |
| `OLLAMA_TIMEOUT` | `120` | HTTP timeout in seconds |
| `OLLAMA_API_KEY` | *(empty)* | Optional Bearer token for authenticated proxies |
| `BOT_NAME` | `Black Cat` | Bot's name in prompts |
| `ALLOWED_CHANNEL_IDS` | *(empty = none)* | Comma-separated Discord channel/forum IDs (empty means no server channels are visible) |
| `ALLOW_ALL_CHANNELS` | `false` | Set `true` to allow all server channels the bot has permission to view |
| `ALLOWED_DM_USER_IDS` | *(empty = none)* | Comma-separated Discord user IDs allowed to DM the bot (empty means no one can DM) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local CPU embedding model (`fastembed`) |
| `TZ` | `Asia/Hong_Kong` | IANA timezone for logs and message timestamps |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `DECISION_DEBUG` | `false` | Log full decision details (prompt, tool order, tool results) at `INFO` level |
| `DEBUG_FALLBACK_CHANNEL_ID` | *(empty)* | Optional debug Discord channel ID to fall back to when the bot lacks write permission in a channel |

### Behavior & Core DNA (`config/core.yaml`)
Mounted directly into the container—edit and run `docker compose restart black-cat` (no rebuild required):
- `core_prompt` — immutable bare-bones identity, boundaries, and Discord-only awareness
- `debounce_seconds` / `channel_cooldown_seconds` — message burst batching and unsolicited reply pacing
- `max_tool_steps` — upper bound on chained tool calls per wakeup
- `idle_consolidation_minutes` / `self_reflection_interval_messages` — memory extraction & personality evolution cadence

---

## Inspecting Memory & Personality

Everything is stored in a single SQLite file at `./data/memory.db`:

```bash
# Recent saved messages (newest first)
sqlite3 data/memory.db "SELECT id, channel_id, datetime(created_at, 'unixepoch'), author_name, is_bot, is_external_bot, content FROM messages ORDER BY created_at DESC LIMIT 20;"

# Recent private thoughts (silent observations)
sqlite3 data/memory.db "SELECT id, channel_id, datetime(created_at, 'unixepoch'), thought FROM internal_thoughts ORDER BY id DESC LIMIT 15;"

# Recent episodic memories
sqlite3 data/memory.db "SELECT id, importance, content FROM memories ORDER BY id DESC LIMIT 15;"

# Learned user profiles
sqlite3 data/memory.db "SELECT display_name, affinity, relationship_notes, facts_json FROM user_profiles;"

# Personality evolution timeline
sqlite3 data/memory.db "SELECT id, datetime(created_at, 'unixepoch'), reason FROM self_state_history ORDER BY id DESC LIMIT 10;"

# Current evolving personality
sqlite3 data/memory.db "SELECT mood, traits_and_style, interests_and_opinions, server_vibe FROM self_state;"
```

---

## Project Structure

```text
black-cat/
├── assets/logo.jpg          # Project logo
├── config/core.yaml         # Bare-bones core DNA & behavior timings
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .env.example
└── src/
    ├── main.py              # Discord client, visual extraction, agent loop & follow-up poller
    ├── tools.py             # Tool definitions & safe Discord/memory tool harness
    ├── ollama_client.py     # Async remote Ollama client (native tools + JSON + think control)
    ├── prompt_builder.py    # Static core DNA + dynamic self-state, channels, profiles & memories
    ├── config.py            # Typed settings & YAML config loader
    └── memory/
        ├── db.py            # Single-file SQLite + sqlite-vec schema & CRUD
        ├── embedder.py      # Local CPU ONNX embedder (fastembed)
        ├── retriever.py     # Vector search + recency/importance re-ranking
        └── consolidator.py  # Background idle memory extractor & slow self-reflection
```

---

## Running Tests

Run the automated unit tests inside Docker (no Discord token or Ollama server required):

```bash
docker compose run --rm -v "${PWD}/tests:/app/tests:ro" black-cat sh -c "pip install -q pytest pytest-asyncio && pytest -v"
```

---

## License

MIT
