# Black Cat

A human-like, self-evolving Discord chat entity powered by a **single remote Ollama model** and **single-file `sqlite-vec` memory**.

Instead of acting like a robotic Q&A assistant or a hardcoded roleplay script, Black Cat starts from a bare-bones core prompt, knows it exists strictly inside Discord chat, decides organically whether to **reply**, **react**, or **stay silent**, and gradually develops its own mood, speaking habits, opinions, and relationships from real conversations.

---

## Key Features

- **Bare-Bones Core + Evolving Personality**
  - Immutable minimal system prompt ("DNA") keeps the model grounded and avoids caricature.
  - Personality emerges organically in SQLite (`self_state`): short-term **mood** shifts per conversation, while **speaking style, interests, opinions, and server vibe** evolve gradually through periodic self-reflection.
  - Full versioned history (`self_state_history`) lets you inspect how the bot changed over time or roll back if needed.
- **Discord-Only Self-Awareness & Native Vision**
  - Grounded in its actual medium: knows it can read messages, view posted images, send text, and add emoji reactions—no hallucinated physical actions (`*walks away*`) and no generic AI-assistant tone.
  - Automatically downloads, resizes (≤1024px), and sends Discord image attachments (`png`, `jpg`, `webp`, `gif`), **stickers**, and **custom server emojis** directly to your vision-capable Ollama model, saving a brief `image_summary` into SQLite so it remembers what was shared in future conversations.
- **Natural Participation (Reply, React, or Lurking)**
  - **Single-call decision + generation** using Ollama Structured Outputs—choosing `"ignore"` terminates in ~10 tokens, while `"reply"` reuses the already-evaluated prompt.
  - **Message debouncing** waits a few seconds for multi-message bursts before responding.
  - **Typing simulation**, emoji reactions, and per-channel cooldowns (bypassed on `@mention`, direct replies, or DMs).
- **Human-Like 3-Tier Memory (Zero External Servers)**
  - **Working Memory:** Rolling window of recent channel messages (including messages the bot ignored).
  - **User Profiles:** Structured facts, relationship notes, and affinity per user.
  - **Episodic Vector Memory (`sqlite-vec`):** Recalled using semantic similarity + exponential recency decay + importance scoring—all inside a single `data/memory.db` file.
  - **Async Idle Consolidation:** Extracts memories and updates profiles only after a channel goes quiet, so live replies stay fast.
- **Single-Model Ollama Friendly**
  - Designed for one large model (default: `muse-glimmer-1.5:30b`) hosted on a remote PC via `OLLAMA_URL`.
  - Runs embeddings locally on CPU (`fastembed` ONNX) so Ollama's GPU/VRAM is 100% dedicated to your chat model with zero model swapping.
- **Docker Compose Ready**
  - Single lightweight container with persistent volumes for `memory.db` and the local embedding cache.

---

## Architecture

```text
Discord Message
      │
      ▼
[1. Ingest & Log] ──────────► SQLite `messages` (always logged)
      │
      ▼
[2. Debounce & Cooldown] ───► Batches rapid-fire messages (3s default)
      │
      ▼
[3. Memory Retrieval (CPU)] ─► Working memory + User profiles +
      │                        `sqlite-vec` top-K (similarity + recency + importance)
      ▼
[4. Single-Call Ollama] ────► Remote `OLLAMA_URL` (`muse-glimmer-1.5:30b`)
      │                        JSON output: ignore | react | reply
      ▼
[5. Human-Like Delivery] ───► Typing indicator / emoji reaction / message send

─────────────────────────────────────────────────────────────────────
[6. Background Idle Worker] ─► Runs after channel silence (default 4m):
                               • Extracts episodic memories → `sqlite-vec`
                               • Updates user profiles & short-term mood
                               • Periodically reflects to evolve `self_state`
```

---

## Quick Start (Docker Compose)

### 1. Prerequisites
- **Docker** & **Docker Compose** on the machine running the bot.
- **Ollama** running on another PC on your network (or locally) with your chosen model pulled:
  ```bash
  ollama pull muse-glimmer-1.5:30b
  ```
  > **Remote Ollama tip:** On the PC running Ollama, make sure Ollama listens on your LAN interface by setting `OLLAMA_HOST=0.0.0.0:11434` and allowing port `11434` through the firewall.
- A **Discord Bot Token** from the [Discord Developer Portal](https://discord.com/developers/applications).

### 2. Discord Bot Setup
In the Discord Developer Portal for your application:
1. Go to **Bot** → enable **Message Content Intent** and **Server Members Intent**.
2. Copy the **Bot Token**.
3. Go to **OAuth2 → URL Generator**, select `bot`, and grant:
   - `View Channels`
   - `Send Messages`
   - `Read Message History`
   - `Add Reactions`
4. Open the generated URL to invite the bot to your server.

### 3. Configure & Launch
```bash
cp .env.example .env
```

Edit `.env` and fill in your values:
```env
DISCORD_TOKEN=your_discord_bot_token_here
OLLAMA_URL=http://192.168.1.100:11434
OLLAMA_MODEL=muse-glimmer-1.5:30b
BOT_NAME=Black Cat
ALLOWED_CHANNEL_IDS=123456789012345678
```

Start the bot:
```bash
docker compose up -d --build
```

Follow logs:
```bash
docker compose logs -f black-cat
```

---

## Configuration

### Environment Variables (`.env`)
| Variable | Default | Description |
| --- | --- | --- |
| `DISCORD_TOKEN` | *(required)* | Discord bot token |
| `OLLAMA_URL` | `http://localhost:11434` | URL of your remote Ollama server |
| `OLLAMA_MODEL` | `muse-glimmer-1.5:30b` | Single Ollama model used for decisions, replies, and consolidation |
| `OLLAMA_NUM_CTX` | `16384` | Context window size passed to Ollama |
| `OLLAMA_TIMEOUT` | `120` | HTTP read timeout in seconds |
| `OLLAMA_API_KEY` | *(empty)* | Optional Bearer token if Ollama is behind an auth proxy |
| `BOT_NAME` | `Black Cat` | Display name used in prompts |
| `ALLOWED_CHANNEL_IDS` | *(empty = all)* | Comma-separated channel IDs the bot can read/participate in |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local CPU `fastembed` model for vector memory |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

### Behavior & Core Prompt (`config/core.yaml`)
Tune timings and memory thresholds without rebuilding the container (just restart `docker compose restart black-cat`):
- `debounce_seconds` — wait window for multi-message bursts
- `channel_cooldown_seconds` — minimum gap between unsolicited replies
- `working_memory_messages` — number of recent messages included per turn
- `recalled_memories_limit` — number of long-term memories recalled per turn
- `idle_consolidation_minutes` — silence required before background memory extraction
- `self_reflection_interval_messages` — how often the bot reflects and updates its deeper personality
- `max_images_per_turn` / `max_image_dimension` — caps image attachments per turn and resizes them before sending to Ollama

---

## Inspecting Evolving Memory & Personality

All state lives in a single SQLite file at `./data/memory.db`:

```bash
# View current evolving personality
sqlite3 data/memory.db "SELECT mood, traits_and_style, interests_and_opinions, server_vibe FROM self_state;"

# View personality evolution history
sqlite3 data/memory.db "SELECT id, datetime(created_at, 'unixepoch'), reason FROM self_state_history ORDER BY id DESC LIMIT 10;"

# View learned user profiles
sqlite3 data/memory.db "SELECT display_name, affinity, relationship_notes, facts_json FROM user_profiles;"

# View recent episodic memories
sqlite3 data/memory.db "SELECT id, importance, content FROM memories ORDER BY id DESC LIMIT 15;"
```

---

## Project Structure

```text
black-cat/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .env.example
├── config/
│   └── core.yaml            # Bare-bones core prompt & behavior timings
├── src/
│   ├── main.py              # Discord client, debounce loop, typing & delivery
│   ├── config.py            # Typed settings & YAML config loader
│   ├── ollama_client.py     # Async remote Ollama client (single-model lock + JSON schema)
│   ├── prompt_builder.py    # Static core DNA + dynamic self-state, profiles & memories
│   └── memory/
│       ├── db.py            # Single-file SQLite + sqlite-vec schema & queries
│       ├── embedder.py      # Local CPU ONNX embedder (fastembed)
│       ├── retriever.py     # Vector search + recency/importance re-ranking
│       └── consolidator.py  # Background idle memory extractor & slow self-reflection
├── data/                    # Persistent volume (memory.db)
└── cache/                   # Persistent volume (fastembed ONNX cache)
```

---

## Local Development (Without Docker)

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env
python -m src.main
```

---

## License

MIT
