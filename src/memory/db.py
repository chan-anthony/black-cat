from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import sqlite_vec


@dataclass
class MessageRecord:
    id: str
    channel_id: str
    author_id: str
    author_name: str
    is_bot: bool
    content: str
    reply_to_id: str | None
    created_at: float
    is_external_bot: bool = False


@dataclass
class UserProfile:
    user_id: str
    display_name: str
    facts: list[str]
    relationship_notes: str
    affinity: float
    updated_at: float


@dataclass
class MemoryRecord:
    id: int
    channel_id: str
    user_ids: list[str]
    content: str
    importance: int
    created_at: float
    last_accessed: float
    distance: float = 0.0
    score: float = 0.0


@dataclass
class SelfState:
    mood: str
    traits_and_style: str
    interests_and_opinions: str
    server_vibe: str
    consolidated_msg_count: int
    updated_at: float


@dataclass
class ScheduledFollowup:
    id: int
    channel_id: str
    note: str
    due_at: float
    created_at: float


@dataclass
class InternalThought:
    id: int
    channel_id: str
    thought: str
    created_at: float


class MemoryDB:
    """Single-file SQLite + sqlite-vec store for messages, profiles, memories, and evolving self-state."""

    def __init__(self, db_path: Path, embedding_dim: int = 384) -> None:
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._load_extensions()
        self._needs_vector_reindex = self._check_vector_dim_mismatch()
        self._init_schema()
        self._has_memories = self._check_has_memories()

    def _check_vector_dim_mismatch(self) -> bool:
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='memory_vectors'"
        ).fetchone()
        if row is None or not row["sql"]:
            return False
        return f"float[{self.embedding_dim}]" not in str(row["sql"])

    @property
    def needs_vector_reindex(self) -> bool:
        return self._needs_vector_reindex

    def get_all_memories_for_reindex(self) -> list[tuple[int, str]]:
        rows = self.conn.execute("SELECT id, content FROM memories ORDER BY id ASC").fetchall()
        return [(int(r["id"]), str(r["content"])) for r in rows]

    def rebuild_memory_vectors(self, items: Iterable[tuple[int, list[float]]]) -> int:
        cur = self.conn.cursor()
        cur.execute("DROP TABLE IF EXISTS memory_vectors")
        cur.execute(
            f"""
            CREATE VIRTUAL TABLE memory_vectors USING vec0(
                memory_id INTEGER PRIMARY KEY,
                embedding float[{self.embedding_dim}] distance_metric=cosine
            )
            """
        )
        count = 0
        for memory_id, embedding in items:
            cur.execute(
                "INSERT INTO memory_vectors (memory_id, embedding) VALUES (?, ?)",
                (int(memory_id), sqlite_vec.serialize_float32(embedding)),
            )
            count += 1
        self.conn.commit()
        self._needs_vector_reindex = False
        self._has_memories = count > 0
        return count

    def _load_extensions(self) -> None:
        self.conn.enable_load_extension(True)
        try:
            sqlite_vec.load(self.conn)
        finally:
            self.conn.enable_load_extension(False)

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            f"""
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA temp_store = MEMORY;
            PRAGMA busy_timeout = 5000;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                channel_id TEXT NOT NULL,
                author_id TEXT NOT NULL,
                author_name TEXT NOT NULL,
                is_bot INTEGER NOT NULL DEFAULT 0,
                is_external_bot INTEGER NOT NULL DEFAULT 0,
                content TEXT NOT NULL,
                reply_to_id TEXT,
                created_at REAL NOT NULL,
                consolidated INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_messages_channel_time
                ON messages(channel_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_messages_channel_consolidated
                ON messages(channel_id, consolidated);

            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                facts_json TEXT NOT NULL DEFAULT '[]',
                relationship_notes TEXT NOT NULL DEFAULT '',
                affinity REAL NOT NULL DEFAULT 0.0,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id TEXT NOT NULL,
                user_ids_json TEXT NOT NULL DEFAULT '[]',
                content TEXT NOT NULL,
                importance INTEGER NOT NULL DEFAULT 5,
                created_at REAL NOT NULL,
                last_accessed REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_memories_channel
                ON memories(channel_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS memory_vectors USING vec0(
                memory_id INTEGER PRIMARY KEY,
                embedding float[{self.embedding_dim}] distance_metric=cosine
            );

            CREATE TABLE IF NOT EXISTS self_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                mood TEXT NOT NULL,
                traits_and_style TEXT NOT NULL,
                interests_and_opinions TEXT NOT NULL,
                server_vibe TEXT NOT NULL,
                consolidated_msg_count INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS self_state_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mood TEXT NOT NULL,
                traits_and_style TEXT NOT NULL,
                interests_and_opinions TEXT NOT NULL,
                server_vibe TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS channel_state (
                channel_id TEXT PRIMARY KEY,
                last_bot_reply_at REAL NOT NULL DEFAULT 0,
                last_bot_reaction_at REAL NOT NULL DEFAULT 0,
                last_message_at REAL NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS internal_thoughts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id TEXT NOT NULL,
                thought TEXT NOT NULL,
                created_at REAL NOT NULL,
                consolidated INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_internal_thoughts_channel_time
                ON internal_thoughts(channel_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_internal_thoughts_channel_consolidated
                ON internal_thoughts(channel_id, consolidated);

            CREATE TABLE IF NOT EXISTS scheduled_followups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id TEXT NOT NULL,
                note TEXT NOT NULL,
                due_at REAL NOT NULL,
                created_at REAL NOT NULL,
                done INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_followups_due
                ON scheduled_followups(done, due_at);
            CREATE INDEX IF NOT EXISTS idx_followups_channel_pending
                ON scheduled_followups(channel_id, done, due_at);
            """
        )

        # Safe migration for existing databases created before `is_external_bot` existed
        msg_cols = {row["name"] for row in cur.execute("PRAGMA table_info(messages)").fetchall()}
        if "is_external_bot" not in msg_cols:
            cur.execute("ALTER TABLE messages ADD COLUMN is_external_bot INTEGER NOT NULL DEFAULT 0")

        cs_cols = {row["name"] for row in cur.execute("PRAGMA table_info(channel_state)").fetchall()}
        if "last_bot_reaction_at" not in cs_cols:
            cur.execute("ALTER TABLE channel_state ADD COLUMN last_bot_reaction_at REAL NOT NULL DEFAULT 0")

        now = time.time()
        cur.execute(
            """
            INSERT OR IGNORE INTO self_state (
                id, mood, traits_and_style, interests_and_opinions, server_vibe,
                consolidated_msg_count, updated_at
            ) VALUES (1, ?, ?, ?, ?, 0, ?)
            """,
            (
                "curious, chill, observing the chat",
                "Still getting a feel for the room. Casual, understated, doesn't force conversation.",
                "None formed yet—still learning what people here are into.",
                "New to the server; still picking up on the local humor and norms.",
                now,
            ),
        )
        self.conn.commit()

    def _check_has_memories(self) -> bool:
        row = self.conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone()
        return row is not None

    @property
    def has_memories(self) -> bool:
        return self._has_memories

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _row_to_message(r: sqlite3.Row) -> MessageRecord:
        return MessageRecord(
            id=r["id"],
            channel_id=r["channel_id"],
            author_id=r["author_id"],
            author_name=r["author_name"],
            is_bot=bool(r["is_bot"]),
            is_external_bot=bool(r["is_external_bot"]),
            content=r["content"],
            reply_to_id=r["reply_to_id"],
            created_at=float(r["created_at"]),
        )

    @staticmethod
    def _row_to_memory(r: sqlite3.Row, *, has_distance: bool = False) -> MemoryRecord:
        return MemoryRecord(
            id=int(r["id"]),
            channel_id=r["channel_id"],
            user_ids=json.loads(r["user_ids_json"]),
            content=r["content"],
            importance=int(r["importance"]),
            created_at=float(r["created_at"]),
            last_accessed=float(r["last_accessed"]),
            distance=float(r["distance"]) if has_distance else 0.0,
        )

    # --- Messages ---

    def save_message(
        self,
        *,
        message_id: str,
        channel_id: str,
        author_id: str,
        author_name: str,
        is_bot: bool,
        content: str,
        reply_to_id: str | None,
        created_at: float,
        is_external_bot: bool = False,
        consolidated: bool = False,
        commit: bool = True,
    ) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT OR IGNORE INTO messages (
                id, channel_id, author_id, author_name, is_bot, is_external_bot, content,
                reply_to_id, created_at, consolidated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                channel_id,
                author_id,
                author_name,
                1 if is_bot else 0,
                1 if is_external_bot else 0,
                content,
                reply_to_id,
                created_at,
                1 if consolidated else 0,
            ),
        )
        cur.execute(
            """
            INSERT INTO channel_state (channel_id, last_bot_reply_at, last_message_at)
            VALUES (?, 0, ?)
            ON CONFLICT(channel_id) DO UPDATE SET last_message_at = MAX(last_message_at, excluded.last_message_at)
            """,
            (channel_id, created_at),
        )
        if commit:
            self.conn.commit()

    def get_message(self, message_id: str) -> MessageRecord | None:
        row = self.conn.execute(
            """
            SELECT id, channel_id, author_id, author_name, is_bot, is_external_bot, content, reply_to_id, created_at
            FROM messages WHERE id = ?
            """,
            (message_id,),
        ).fetchone()
        return self._row_to_message(row) if row else None

    def get_messages_by_ids(self, message_ids: Iterable[str]) -> dict[str, MessageRecord]:
        ids = list(dict.fromkeys(str(mid) for mid in message_ids if mid))
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"""
            SELECT id, channel_id, author_id, author_name, is_bot, is_external_bot, content, reply_to_id, created_at
            FROM messages WHERE id IN ({placeholders})
            """,
            ids,
        ).fetchall()
        return {r["id"]: self._row_to_message(r) for r in rows}

    def append_message_note(self, message_id: str, note: str) -> bool:
        clean_note = note.strip()
        if not clean_note:
            return False
        cur = self.conn.execute(
            "UPDATE messages SET content = content || ' ' || ? WHERE id = ?",
            (f"[image description: {clean_note}]", message_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def get_recent_messages(
        self,
        channel_id: str,
        limit: int = 20,
        before_message_id: str | None = None,
    ) -> list[MessageRecord]:
        if before_message_id and str(before_message_id).isdigit():
            rows = self.conn.execute(
                """
                SELECT id, channel_id, author_id, author_name, is_bot, is_external_bot, content, reply_to_id, created_at
                FROM messages
                WHERE channel_id = ? AND CAST(id AS INTEGER) < ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (channel_id, int(before_message_id), limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT id, channel_id, author_id, author_name, is_bot, is_external_bot, content, reply_to_id, created_at
                FROM messages
                WHERE channel_id = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (channel_id, limit),
            ).fetchall()
        return [self._row_to_message(r) for r in reversed(rows)]

    def get_unconsolidated_messages(self, channel_id: str, limit: int = 80) -> list[MessageRecord]:
        rows = self.conn.execute(
            """
            SELECT id, channel_id, author_id, author_name, is_bot, is_external_bot, content, reply_to_id, created_at
            FROM messages
            WHERE channel_id = ? AND consolidated = 0
            ORDER BY created_at ASC LIMIT ?
            """,
            (channel_id, limit),
        ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def mark_messages_consolidated(self, message_ids: Iterable[str]) -> None:
        ids = list(message_ids)
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        self.conn.execute(f"UPDATE messages SET consolidated = 1 WHERE id IN ({placeholders})", ids)
        self.conn.commit()

    def get_idle_channels(self, idle_before_ts: float, min_unconsolidated: int) -> list[str]:
        rows = self.conn.execute(
            """
            SELECT cs.channel_id
            FROM channel_state cs
            JOIN (
                SELECT channel_id, COUNT(*) AS cnt
                FROM messages
                WHERE consolidated = 0
                GROUP BY channel_id
            ) m ON cs.channel_id = m.channel_id
            WHERE cs.last_message_at <= ? AND m.cnt >= ?
            """,
            (idle_before_ts, min_unconsolidated),
        ).fetchall()
        return [r["channel_id"] for r in rows]

    # --- Channel State ---

    def get_last_bot_reply_at(self, channel_id: str) -> float:
        row = self.conn.execute(
            "SELECT last_bot_reply_at FROM channel_state WHERE channel_id = ?",
            (channel_id,),
        ).fetchone()
        return float(row["last_bot_reply_at"]) if row else 0.0

    def update_last_bot_reply_at(self, channel_id: str, ts: float) -> None:
        self.conn.execute(
            """
            INSERT INTO channel_state (channel_id, last_bot_reply_at, last_message_at)
            VALUES (?, ?, ?)
            ON CONFLICT(channel_id) DO UPDATE SET last_bot_reply_at = excluded.last_bot_reply_at
            """,
            (channel_id, ts, ts),
        )
        self.conn.commit()

    def get_last_bot_reaction_at(self, channel_id: str) -> float:
        row = self.conn.execute(
            "SELECT last_bot_reaction_at FROM channel_state WHERE channel_id = ?",
            (channel_id,),
        ).fetchone()
        return float(row["last_bot_reaction_at"]) if row else 0.0

    def update_last_bot_reaction_at(self, channel_id: str, ts: float) -> None:
        self.conn.execute(
            """
            INSERT INTO channel_state (channel_id, last_bot_reaction_at, last_message_at)
            VALUES (?, ?, ?)
            ON CONFLICT(channel_id) DO UPDATE SET last_bot_reaction_at = excluded.last_bot_reaction_at
            """,
            (channel_id, ts, ts),
        )
        self.conn.commit()

    # --- Internal Thoughts ---

    def save_internal_thought(
        self,
        *,
        channel_id: str,
        thought: str,
        created_at: float | None = None,
    ) -> int | None:
        clean = " ".join(thought.split()).strip()
        if not clean or clean == "(no reason given)":
            return None
        ts = created_at if created_at is not None else time.time()
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO internal_thoughts (channel_id, thought, created_at, consolidated)
            VALUES (?, ?, ?, 0)
            """,
            (channel_id, clean[:400], ts),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def get_recent_internal_thoughts(self, channel_id: str, limit: int = 5) -> list[InternalThought]:
        rows = self.conn.execute(
            """
            SELECT id, channel_id, thought, created_at
            FROM internal_thoughts
            WHERE channel_id = ?
            ORDER BY created_at DESC LIMIT ?
            """,
            (channel_id, limit),
        ).fetchall()
        return [
            InternalThought(
                id=int(r["id"]),
                channel_id=r["channel_id"],
                thought=r["thought"],
                created_at=float(r["created_at"]),
            )
            for r in reversed(rows)
        ]

    def get_unconsolidated_internal_thoughts(
        self,
        channel_id: str,
        limit: int = 40,
        until_ts: float | None = None,
    ) -> list[InternalThought]:
        if until_ts is not None:
            rows = self.conn.execute(
                """
                SELECT id, channel_id, thought, created_at
                FROM internal_thoughts
                WHERE channel_id = ? AND consolidated = 0 AND created_at <= ?
                ORDER BY created_at ASC LIMIT ?
                """,
                (channel_id, float(until_ts), limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT id, channel_id, thought, created_at
                FROM internal_thoughts
                WHERE channel_id = ? AND consolidated = 0
                ORDER BY created_at ASC LIMIT ?
                """,
                (channel_id, limit),
            ).fetchall()
        return [
            InternalThought(
                id=int(r["id"]),
                channel_id=r["channel_id"],
                thought=r["thought"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def mark_internal_thoughts_consolidated(self, thought_ids: Iterable[int]) -> None:
        ids = list(thought_ids)
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        self.conn.execute(
            f"UPDATE internal_thoughts SET consolidated = 1 WHERE id IN ({placeholders})",
            ids,
        )
        self.conn.commit()

    # --- User Profiles ---

    def get_user_profiles(self, user_ids: Iterable[str]) -> list[UserProfile]:
        ids = list(dict.fromkeys(user_ids))
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"""
            SELECT user_id, display_name, facts_json, relationship_notes, affinity, updated_at
            FROM user_profiles WHERE user_id IN ({placeholders})
            """,
            ids,
        ).fetchall()
        return [
            UserProfile(
                user_id=r["user_id"],
                display_name=r["display_name"],
                facts=json.loads(r["facts_json"]),
                relationship_notes=r["relationship_notes"],
                affinity=float(r["affinity"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    def upsert_user_profile(
        self,
        *,
        user_id: str,
        display_name: str,
        new_facts: list[str],
        relationship_notes: str | None = None,
        affinity_delta: float = 0.0,
    ) -> None:
        existing = self.get_user_profiles([user_id])
        now = time.time()
        if existing:
            prof = existing[0]
            merged_facts = list(prof.facts)
            lower_existing = {f.lower() for f in merged_facts}
            for fact in new_facts:
                clean = fact.strip()
                if clean and clean.lower() not in lower_existing:
                    merged_facts.append(clean)
                    lower_existing.add(clean.lower())
            merged_facts = merged_facts[-20:]
            notes = relationship_notes.strip() if relationship_notes else prof.relationship_notes
            affinity = max(-1.0, min(1.0, prof.affinity + affinity_delta))
            name = display_name or prof.display_name
        else:
            merged_facts = [f.strip() for f in new_facts if f.strip()][:20]
            notes = (relationship_notes or "").strip()
            affinity = max(-1.0, min(1.0, affinity_delta))
            name = display_name

        self.conn.execute(
            """
            INSERT INTO user_profiles (
                user_id, display_name, facts_json, relationship_notes, affinity, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                display_name = excluded.display_name,
                facts_json = excluded.facts_json,
                relationship_notes = excluded.relationship_notes,
                affinity = excluded.affinity,
                updated_at = excluded.updated_at
            """,
            (user_id, name, json.dumps(merged_facts), notes, affinity, now),
        )
        self.conn.commit()

    # --- Episodic Memories (sqlite-vec) ---

    def add_memory(
        self,
        *,
        channel_id: str,
        user_ids: list[str],
        content: str,
        importance: int,
        embedding: list[float],
    ) -> int:
        now = time.time()
        importance = max(1, min(10, int(importance)))
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO memories (
                channel_id, user_ids_json, content, importance, created_at, last_accessed
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (channel_id, json.dumps(user_ids), content.strip(), importance, now, now),
        )
        memory_id = int(cur.lastrowid)
        cur.execute(
            "INSERT INTO memory_vectors (memory_id, embedding) VALUES (?, ?)",
            (memory_id, sqlite_vec.serialize_float32(embedding)),
        )
        self.conn.commit()
        self._has_memories = True
        return memory_id

    def search_memories(self, query_embedding: list[float], limit: int = 20) -> list[MemoryRecord]:
        if not self._has_memories:
            return []
        rows = self.conn.execute(
            """
            SELECT m.id, m.channel_id, m.user_ids_json, m.content,
                   m.importance, m.created_at, m.last_accessed, v.distance
            FROM memory_vectors v
            JOIN memories m ON m.id = v.memory_id
            WHERE v.embedding MATCH ? AND k = ?
            ORDER BY v.distance ASC
            """,
            (sqlite_vec.serialize_float32(query_embedding), limit),
        ).fetchall()
        return [self._row_to_memory(r, has_distance=True) for r in rows]

    def get_recent_memories(self, limit: int = 20) -> list[MemoryRecord]:
        rows = self.conn.execute(
            """
            SELECT id, channel_id, user_ids_json, content, importance, created_at, last_accessed
            FROM memories ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def touch_memories(self, memory_ids: Iterable[int]) -> None:
        ids = list(memory_ids)
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        self.conn.execute(
            f"UPDATE memories SET last_accessed = ? WHERE id IN ({placeholders})",
            [time.time(), *ids],
        )
        self.conn.commit()

    # --- Evolving Self-State ---

    def get_self_state(self) -> SelfState:
        row = self.conn.execute(
            """
            SELECT mood, traits_and_style, interests_and_opinions, server_vibe,
                   consolidated_msg_count, updated_at
            FROM self_state WHERE id = 1
            """
        ).fetchone()
        return SelfState(
            mood=row["mood"],
            traits_and_style=row["traits_and_style"],
            interests_and_opinions=row["interests_and_opinions"],
            server_vibe=row["server_vibe"],
            consolidated_msg_count=int(row["consolidated_msg_count"]),
            updated_at=float(row["updated_at"]),
        )

    def update_self_state(
        self,
        *,
        mood: str | None = None,
        traits_and_style: str | None = None,
        interests_and_opinions: str | None = None,
        server_vibe: str | None = None,
        add_consolidated_msgs: int = 0,
        record_history: bool = False,
        history_reason: str = "",
    ) -> SelfState:
        current = self.get_self_state()
        now = time.time()
        new_mood = mood.strip() if mood and mood.strip() else current.mood
        new_traits = traits_and_style.strip() if traits_and_style and traits_and_style.strip() else current.traits_and_style
        new_interests = interests_and_opinions.strip() if interests_and_opinions and interests_and_opinions.strip() else current.interests_and_opinions
        new_vibe = server_vibe.strip() if server_vibe and server_vibe.strip() else current.server_vibe
        new_count = current.consolidated_msg_count + add_consolidated_msgs

        self.conn.execute(
            """
            UPDATE self_state
            SET mood = ?, traits_and_style = ?, interests_and_opinions = ?,
                server_vibe = ?, consolidated_msg_count = ?, updated_at = ?
            WHERE id = 1
            """,
            (new_mood, new_traits, new_interests, new_vibe, new_count, now),
        )
        if record_history:
            self.conn.execute(
                """
                INSERT INTO self_state_history (
                    mood, traits_and_style, interests_and_opinions, server_vibe, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (new_mood, new_traits, new_interests, new_vibe, history_reason, now),
            )
        self.conn.commit()
        return self.get_self_state()

    # --- Scheduled Follow-Ups ---

    def schedule_followup(self, *, channel_id: str, due_at: float, note: str) -> int:
        now = time.time()
        due_ts = max(now + 1.0, min(now + 86400.0 * 365, float(due_at)))
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO scheduled_followups (channel_id, note, due_at, created_at, done)
            VALUES (?, ?, ?, ?, 0)
            """,
            (channel_id, note.strip(), due_ts, now),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    @staticmethod
    def _row_to_followup(r: sqlite3.Row) -> ScheduledFollowup:
        return ScheduledFollowup(
            id=int(r["id"]),
            channel_id=r["channel_id"],
            note=r["note"],
            due_at=float(r["due_at"]),
            created_at=float(r["created_at"]),
        )

    def get_pending_followups(self, channel_id: str, limit: int = 10) -> list[ScheduledFollowup]:
        rows = self.conn.execute(
            """
            SELECT id, channel_id, note, due_at, created_at
            FROM scheduled_followups
            WHERE channel_id = ? AND done = 0
            ORDER BY due_at ASC LIMIT ?
            """,
            (channel_id, limit),
        ).fetchall()
        return [self._row_to_followup(r) for r in rows]

    def update_followup(
        self,
        *,
        followup_id: int,
        channel_id: str,
        due_at: float | None = None,
        note: str | None = None,
    ) -> ScheduledFollowup | None:
        now = time.time()
        new_due = (
            max(now + 1.0, min(now + 86400.0 * 365, float(due_at)))
            if due_at is not None
            else None
        )
        new_note = note.strip() if note is not None and note.strip() else None
        row = self.conn.execute(
            """
            UPDATE scheduled_followups
            SET due_at = COALESCE(?, due_at),
                note = COALESCE(?, note)
            WHERE id = ? AND channel_id = ? AND done = 0
            RETURNING id, channel_id, note, due_at, created_at
            """,
            (new_due, new_note, int(followup_id), channel_id),
        ).fetchone()
        if row is None:
            return None
        self.conn.commit()
        return self._row_to_followup(row)

    def cancel_followup(self, *, followup_id: int, channel_id: str) -> bool:
        cur = self.conn.execute(
            "UPDATE scheduled_followups SET done = 1 WHERE id = ? AND channel_id = ? AND done = 0",
            (int(followup_id), channel_id),
        )
        if cur.rowcount == 0:
            return False
        self.conn.commit()
        return True

    def get_due_followups(self, now_ts: float | None = None, limit: int = 5) -> list[ScheduledFollowup]:
        ts = now_ts if now_ts is not None else time.time()
        rows = self.conn.execute(
            """
            SELECT id, channel_id, note, due_at, created_at
            FROM scheduled_followups
            WHERE done = 0 AND due_at <= ?
            ORDER BY due_at ASC LIMIT ?
            """,
            (ts, limit),
        ).fetchall()
        return [self._row_to_followup(r) for r in rows]

    def mark_followup_done(self, followup_id: int) -> None:
        self.conn.execute("UPDATE scheduled_followups SET done = 1 WHERE id = ?", (int(followup_id),))
        self.conn.commit()

    def pop_due_followups(self, now_ts: float | None = None, limit: int = 5) -> list[ScheduledFollowup]:
        items = self.get_due_followups(now_ts=now_ts, limit=limit)
        if not items:
            return []
        ids = [item.id for item in items]
        placeholders = ",".join("?" for _ in ids)
        self.conn.execute(f"UPDATE scheduled_followups SET done = 1 WHERE id IN ({placeholders})", ids)
        self.conn.commit()
        return items
