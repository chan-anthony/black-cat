from __future__ import annotations

import time
from pathlib import Path

from src.memory.db import MemoryDB


def test_messages_pagination_and_notes(tmp_path: Path):
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        base_ts = 1700000000.0
        for i in range(1, 6):
            db.save_message(
                message_id=str(1000 + i),
                channel_id="chan1",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content=f"msg {i}",
                reply_to_id=None,
                created_at=base_ts + i,
            )

        # Latest 2
        latest = db.get_recent_messages("chan1", limit=2)
        assert [m.id for m in latest] == ["1004", "1005"]

        # Paginate before 1004
        older = db.get_recent_messages("chan1", limit=2, before_message_id="1004")
        assert [m.id for m in older] == ["1002", "1003"]

        # Single message lookup + image note
        assert db.append_message_note("1005", "a black cat on a keyboard") is True
        assert db.append_message_note("9999", "nonexistent") is False
        fetched = db.get_message("1005")
        assert fetched is not None
        assert "[image description: a black cat on a keyboard]" in fetched.content

        by_ids = db.get_messages_by_ids(["1001", "1005", "9999"])
        assert set(by_ids.keys()) == {"1001", "1005"}
    finally:
        db.close()


def test_sqlite_vec_episodic_memory_search(tmp_path: Path):
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        id1 = db.add_memory(
            channel_id="chan1",
            user_ids=["u1"],
            content="Alice loves tonkotsu ramen",
            importance=8,
            embedding=[1.0, 0.0, 0.0, 0.0],
        )
        db.add_memory(
            channel_id="chan1",
            user_ids=["u2"],
            content="Bob plays Elden Ring",
            importance=6,
            embedding=[0.0, 1.0, 0.0, 0.0],
        )

        hits = db.search_memories([0.98, 0.02, 0.0, 0.0], limit=2)
        assert len(hits) == 2
        assert hits[0].id == id1
        assert hits[0].distance < hits[1].distance
    finally:
        db.close()


def test_user_profiles_and_self_state_history(tmp_path: Path):
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        db.upsert_user_profile(
            user_id="u1",
            display_name="Alice",
            new_facts=["likes cats", "Lives in HK"],
            relationship_notes="friendly",
            affinity_delta=0.15,
        )
        # Duplicate fact (case-insensitive) should not be duplicated
        db.upsert_user_profile(
            user_id="u1",
            display_name="Alice",
            new_facts=["LIKES CATS", "plays piano"],
            affinity_delta=0.1,
        )
        profs = db.get_user_profiles(["u1"])
        assert len(profs) == 1
        assert profs[0].facts == ["likes cats", "Lives in HK", "plays piano"]
        assert abs(profs[0].affinity - 0.25) < 1e-6

        state = db.update_self_state(
            mood="relaxed",
            traits_and_style="warm and concise",
            add_consolidated_msgs=10,
            record_history=True,
            history_reason="first reflection",
        )
        assert state.mood == "relaxed"
        assert state.consolidated_msg_count == 10
        hist = db.conn.execute("SELECT reason FROM self_state_history").fetchall()
        assert [r["reason"] for r in hist] == ["first reflection"]
    finally:
        db.close()


def test_scheduled_followups_and_idle_channels(tmp_path: Path):
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        now = time.time()
        fid = db.schedule_followup(channel_id="chan1", due_at=now + 5.0, note="check back")
        assert fid > 0
        # Not due immediately
        assert db.pop_due_followups(now_ts=now) == []
        # Due in the future
        due = db.pop_due_followups(now_ts=now + 10.0)
        assert len(due) == 1
        assert due[0].note == "check back"
        # Popped once -> marked done
        assert db.pop_due_followups(now_ts=now + 20.0) == []

        # Idle channel detection
        old_ts = time.time() - 600
        for i in range(6):
            db.save_message(
                message_id=str(2000 + i),
                channel_id="chan2",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content=f"hello {i}",
                reply_to_id=None,
                created_at=old_ts + i,
            )
        idle = db.get_idle_channels(idle_before_ts=time.time() - 240, min_unconsolidated=6)
        assert idle == ["chan2"]
    finally:
        db.close()


def test_external_bot_flag_and_schema_migration(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "legacy.db"
    # Create a legacy messages table without `is_external_bot`
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            channel_id TEXT NOT NULL,
            author_id TEXT NOT NULL,
            author_name TEXT NOT NULL,
            is_bot INTEGER NOT NULL DEFAULT 0,
            content TEXT NOT NULL,
            reply_to_id TEXT,
            created_at REAL NOT NULL,
            consolidated INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.commit()
    conn.close()

    db = MemoryDB(db_path, embedding_dim=4)
    try:
        db.save_message(
            message_id="3001",
            channel_id="chan1",
            author_id="wh1",
            author_name="GitHub",
            is_bot=False,
            is_external_bot=True,
            content="[embed: Release v2.0]",
            reply_to_id=None,
            created_at=1700000000.0,
        )
        msg = db.get_message("3001")
        assert msg is not None
        assert msg.is_bot is False
        assert msg.is_external_bot is True

        unconsolidated = db.get_unconsolidated_messages("chan1")
        assert len(unconsolidated) == 1
        assert unconsolidated[0].is_external_bot is True
    finally:
        db.close()


def test_internal_thoughts_and_reaction_timestamp_migration(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "legacy_state.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE channel_state (
            channel_id TEXT PRIMARY KEY,
            last_bot_reply_at REAL NOT NULL DEFAULT 0,
            last_message_at REAL NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute("INSERT INTO channel_state VALUES ('chan1', 100.0, 200.0)")
    conn.commit()
    conn.close()

    db = MemoryDB(db_path, embedding_dim=4)
    try:
        # Reaction timestamp defaults to 0.0 after migration and updates cleanly
        assert db.get_last_bot_reaction_at("chan1") == 0.0
        db.update_last_bot_reaction_at("chan1", 250.0)
        assert db.get_last_bot_reaction_at("chan1") == 250.0
        assert db.get_last_bot_reply_at("chan1") == 100.0

        # Empty or placeholder thoughts are ignored
        assert db.save_internal_thought(channel_id="chan1", thought="   ") is None
        assert db.save_internal_thought(channel_id="chan1", thought="(no reason given)") is None

        tid1 = db.save_internal_thought(channel_id="chan1", thought="Alice seems excited", created_at=300.0)
        tid2 = db.save_internal_thought(channel_id="chan1", thought="let Bob reply first", created_at=310.0)
        assert tid1 is not None and tid2 is not None

        recent = db.get_recent_internal_thoughts("chan1", limit=5)
        assert [t.thought for t in recent] == ["Alice seems excited", "let Bob reply first"]

        unconsolidated = db.get_unconsolidated_internal_thoughts("chan1")
        assert [t.id for t in unconsolidated] == [tid1, tid2]

        db.mark_internal_thoughts_consolidated([tid1])
        still_unconsolidated = db.get_unconsolidated_internal_thoughts("chan1")
        assert [t.id for t in still_unconsolidated] == [tid2]

        # Timestamp upper-bound filtering
        tid3 = db.save_internal_thought(channel_id="chan1", thought="later thought", created_at=400.0)
        assert tid3 is not None
        bounded = db.get_unconsolidated_internal_thoughts("chan1", until_ts=350.0)
        assert [t.id for t in bounded] == [tid2]
    finally:
        db.close()


def test_get_due_followups_and_mark_done(tmp_path: Path):
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        now = time.time()
        fid = db.schedule_followup(channel_id="chan1", due_at=now + 5.0, note="ping later")
        due = db.get_due_followups(now_ts=now + 10.0)
        assert [f.id for f in due] == [fid]
        # Still pending until explicitly marked done
        assert [f.id for f in db.get_due_followups(now_ts=now + 10.0)] == [fid]
        db.mark_followup_done(fid)
        assert db.get_due_followups(now_ts=now + 10.0) == []
    finally:
        db.close()


def test_pending_edit_and_cancel_followups(tmp_path: Path):
    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        now = time.time()
        f1 = db.schedule_followup(channel_id="chan1", due_at=now + 600.0, note="check oven")
        f2 = db.schedule_followup(channel_id="chan1", due_at=now + 300.0, note="take meds")
        f_other = db.schedule_followup(channel_id="chan2", due_at=now + 200.0, note="other channel")

        # Ordered by due_at ASC and scoped to channel
        pending = db.get_pending_followups("chan1")
        assert [f.id for f in pending] == [f2, f1]

        # Partial edit: note only
        upd_note = db.update_followup(followup_id=f1, channel_id="chan1", note="check pasta")
        assert upd_note is not None
        assert upd_note.note == "check pasta"
        assert abs(upd_note.due_at - (now + 600.0)) < 2.0

        # Partial edit: due_at only
        upd_time = db.update_followup(followup_id=f1, channel_id="chan1", due_at=now + 1200.0)
        assert upd_time is not None
        assert upd_time.note == "check pasta"
        assert abs(upd_time.due_at - (now + 1200.0)) < 2.0

        # Cross-channel edit/cancel is rejected
        assert db.update_followup(followup_id=f_other, channel_id="chan1", note="nope") is None
        assert db.cancel_followup(followup_id=f_other, channel_id="chan1") is False

        # Cancel f2 -> no longer pending, second cancel returns False
        assert db.cancel_followup(followup_id=f2, channel_id="chan1") is True
        assert db.cancel_followup(followup_id=f2, channel_id="chan1") is False
        assert db.update_followup(followup_id=f2, channel_id="chan1", note="too late") is None
        assert [f.id for f in db.get_pending_followups("chan1")] == [f1]
        assert [f.id for f in db.get_pending_followups("chan2")] == [f_other]
    finally:
        db.close()


def test_vector_dimension_mismatch_detection_and_rebuild(tmp_path: Path):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from src.main import _reindex_memory_vectors

    db_path = tmp_path / "memory.db"
    db4 = MemoryDB(db_path, embedding_dim=4)
    try:
        assert db4.needs_vector_reindex is False
        db4.add_memory(
            channel_id="c1",
            user_ids=["u1"],
            content="Alice loves ramen",
            importance=8,
            embedding=[1.0, 0.0, 0.0, 0.0],
        )
        db4.add_memory(
            channel_id="c1",
            user_ids=["u2"],
            content="Bob plays Elden Ring",
            importance=6,
            embedding=[0.0, 1.0, 0.0, 0.0],
        )
    finally:
        db4.close()

    # Reopen with a different embedding dimension -> detected and auto-reindexed
    db6 = MemoryDB(db_path, embedding_dim=6)
    try:
        assert db6.needs_vector_reindex is True
        embedder = MagicMock()
        embedder.embed_batch = AsyncMock(
            return_value=[
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        count = asyncio.run(_reindex_memory_vectors(db6, embedder))
        assert count == 2
        assert db6.needs_vector_reindex is False
        hits = db6.search_memories([0.99, 0.01, 0.0, 0.0, 0.0, 0.0], limit=2)
        assert len(hits) == 2
        assert hits[0].content == "Alice loves ramen"
    finally:
        db6.close()


def test_memory_retriever_ranking_threshold_and_touch(tmp_path: Path):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from src.memory.db import MessageRecord
    from src.memory.retriever import MemoryRetriever

    db = MemoryDB(tmp_path / "memory.db", embedding_dim=4)
    try:
        id_important = db.add_memory(
            channel_id="c1",
            user_ids=["u1"],
            content="Alice won the robotics tournament",
            importance=10,
            embedding=[0.95, 0.05, 0.0, 0.0],
        )
        id_low = db.add_memory(
            channel_id="c1",
            user_ids=["u1"],
            content="Alice bought pens",
            importance=2,
            embedding=[0.95, 0.05, 0.0, 0.0],
        )
        db.add_memory(
            channel_id="c1",
            user_ids=["u2"],
            content="Unrelated topic",
            importance=9,
            embedding=[0.0, 0.0, 1.0, 0.0],
        )
        # Age `id_low` so recency + importance favor `id_important`
        old_ts = time.time() - 86400.0 * 30
        db.conn.execute("UPDATE memories SET last_accessed = ? WHERE id = ?", (old_ts, id_low))
        db.conn.commit()

        embedder = MagicMock()
        embedder.embed = AsyncMock(return_value=[1.0, 0.0, 0.0, 0.0])
        retriever = MemoryRetriever(db=db, embedder=embedder)

        recent_msgs = [
            MessageRecord(
                id="1",
                channel_id="c1",
                author_id="u1",
                author_name="Alice",
                is_bot=False,
                content="remember the robotics tournament?",
                reply_to_id=None,
                created_at=time.time(),
            )
        ]
        recalled = asyncio.run(retriever.recall(recent_msgs, limit=5, min_similarity=0.5))
        assert [m.id for m in recalled] == [id_important, id_low]
        assert recalled[0].score > recalled[1].score
        # touch_memories updated last_accessed for recalled rows
        row = db.conn.execute("SELECT last_accessed FROM memories WHERE id = ?", (id_low,)).fetchone()
        assert float(row["last_accessed"]) > old_ts
    finally:
        db.close()
