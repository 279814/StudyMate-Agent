# StudyMate Session Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build persistent single-user chat sessions, database-backed long-term memory CRUD, prompt context injection, and a three-column Streamlit UI for StudyMate Agent.

**Architecture:** Use SQLite as the single source of truth for chat sessions, chat messages, user profile, learning records, quiz results, and weaknesses. FastAPI exposes session/chat/memory endpoints; LangGraph receives current session memory, long-term memory, and the current turn's RAG result; Streamlit renders sessions, chat, and editable long-term memory without logs.

**Tech Stack:** Python 3.13, FastAPI, Pydantic v2, SQLite, LangGraph, LangChain, Chroma, Streamlit, pytest.

---

## File structure and responsibilities

- Modify `app/memory/db.py`: add `chat_sessions` and `chat_messages` schema plus indexes; enable safe cascade behavior through repository deletes.
- Modify `app/memory/repository.py`: add all session/message methods and CRUD methods for profile, learning records, quiz results, and weaknesses; expand memory snapshot to include quiz results and record IDs.
- Modify `app/agent/schemas.py`: add session-aware chat request/response schemas and reusable chat message schema.
- Modify `app/agent/state.py`: add `session_messages`, `long_term_memory`, and prompt context fields.
- Modify `app/tools/memory.py`: centralize long-term memory, session memory, and RAG formatting for prompts.
- Modify `app/agent/prompts.py`: update prompts so every node receives long-term memory, current session memory, and current-turn RAG context.
- Modify `app/agent/graph.py`: retrieve RAG context once per chat turn, inject context into all model nodes, and use session ID as the graph thread ID at the API layer.
- Modify `app/api/routes.py`: add fixed user ID, session endpoints, memory CRUD endpoints, and session-aware chat persistence.
- Replace `web/streamlit_app.py`: render three columns: sessions, chat, long-term memory CRUD; remove log display.
- Modify `tests/test_memory.py`: cover repository persistence and CRUD.
- Create `tests/test_memory_context.py`: cover prompt context formatting and exclusion of logs.
- Create `tests/test_api_sessions_memory.py`: cover FastAPI session/chat/memory behavior with a fake graph.

---

### Task 1: SQLite schema and repository session persistence

**Files:**
- Modify: `app/memory/db.py`
- Modify: `app/memory/repository.py`
- Test: `tests/test_memory.py`

- [ ] **Step 1: Add failing repository tests**

Append these tests to `tests/test_memory.py`:

```python

def test_create_session_and_append_messages(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    session = repo.create_session("u1", title="2026-06-10 10:00:00")
    user_message = repo.add_chat_message(session["id"], "user", "什么是 RAG？")
    assistant_message = repo.add_chat_message(session["id"], "assistant", "RAG 是检索增强生成。")

    loaded = repo.get_session(session["id"], "u1")
    messages = repo.get_chat_messages(session["id"])

    assert loaded is not None
    assert loaded["title"] == "2026-06-10 10:00:00"
    assert user_message["role"] == "user"
    assert assistant_message["role"] == "assistant"
    assert [item["content"] for item in messages] == ["什么是 RAG？", "RAG 是检索增强生成。"]


def test_list_sessions_orders_by_created_at_desc(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    first = repo.create_session("u1", title="first")
    second = repo.create_session("u1", title="second")
    with repo._connect() as connection:  # repository-level test controls timestamps explicitly
        connection.execute("UPDATE chat_sessions SET created_at = '2026-06-10 09:00:00' WHERE id = ?", (first["id"],))
        connection.execute("UPDATE chat_sessions SET created_at = '2026-06-10 10:00:00' WHERE id = ?", (second["id"],))
        connection.commit()

    sessions = repo.list_sessions("u1")

    assert [item["id"] for item in sessions] == [second["id"], first["id"]]


def test_delete_session_removes_messages(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    session = repo.create_session("u1")
    repo.add_chat_message(session["id"], "user", "hello")

    assert repo.delete_session(session["id"], "u1") is True
    assert repo.get_session(session["id"], "u1") is None
    assert repo.get_chat_messages(session["id"]) == []


def test_memory_snapshot_includes_quizzes_and_excludes_logs(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    repo.save_goal("u1", "准备 AI 面试", "2 小时", ["RAG"])
    repo.save_learning_record("u1", "我学了 RAG", ["RAG"], ["MRR"], "RAG 已学习，MRR 需要复习。")
    repo.save_quiz_result("u1", "MRR 是什么？", "排序指标", 75, "需要补充第一个正确结果。")
    repo.save_agent_log("u1", "learn_topic", "rag_retriever", {"query": "x"}, {"chunks": []}, "debug answer")

    snapshot = repo.get_memory_snapshot("u1")

    assert snapshot["profile"]["goal"] == "准备 AI 面试"
    assert snapshot["learning_records"][0]["summary"] == "RAG 已学习，MRR 需要复习。"
    assert snapshot["quiz_results"][0]["score"] == 75
    assert snapshot["weaknesses"][0]["topic"] == "MRR"
    assert "agent_logs" not in snapshot
```

- [ ] **Step 2: Run the repository tests and verify they fail**

Run:

```bash
uv run pytest tests/test_memory.py -v
```

Expected result: failures mention missing methods such as `create_session`, `add_chat_message`, `get_session`, `get_chat_messages`, `list_sessions`, `delete_session`, or missing `learning_records` / `quiz_results` keys.

- [ ] **Step 3: Extend SQLite schema**

Modify `app/memory/db.py` so `SCHEMA` includes these tables and indexes after `agent_logs`:

```python
CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_created
ON chat_sessions(user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
ON chat_messages(session_id, id ASC);
```

Keep the existing tables unchanged so existing local databases migrate through `CREATE TABLE IF NOT EXISTS`.

- [ ] **Step 4: Implement repository session and CRUD foundations**

Modify `app/memory/repository.py` imports:

```python
from datetime import datetime
import json
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4
```

Update `_connect()`:

```python
    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection
```

Add helper methods inside `MemoryRepository`:

```python
    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    @staticmethod
    def _json_list(value: str | None) -> list[str]:
        if not value:
            return []
        loaded = json.loads(value)
        return loaded if isinstance(loaded, list) else []

    @staticmethod
    def _session_title() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
```

Add session methods:

```python
    def create_session(self, user_id: str, title: str | None = None) -> dict[str, Any]:
        session_id = str(uuid4())
        session_title = title or self._session_title()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO chat_sessions(id, user_id, title)
                VALUES (?, ?, ?)
                """,
                (session_id, user_id, session_title),
            )
            row = connection.execute(
                "SELECT id, user_id, title, created_at, updated_at FROM chat_sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            connection.commit()
        result = self._row_to_dict(row)
        assert result is not None
        return result

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, user_id, title, created_at, updated_at
                FROM chat_sessions
                WHERE user_id = ?
                ORDER BY datetime(created_at) DESC, id DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_session(self, session_id: str, user_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, user_id, title, created_at, updated_at
                FROM chat_sessions
                WHERE id = ? AND user_id = ?
                """,
                (session_id, user_id),
            ).fetchone()
        return self._row_to_dict(row)

    def add_chat_message(self, session_id: str, role: str, content: str) -> dict[str, Any]:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO chat_messages(session_id, role, content)
                VALUES (?, ?, ?)
                """,
                (session_id, role, content),
            )
            connection.execute(
                "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,),
            )
            row = connection.execute(
                """
                SELECT id, session_id, role, content, created_at
                FROM chat_messages
                WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()
            connection.commit()
        result = self._row_to_dict(row)
        assert result is not None
        return result

    def get_chat_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if limit is None:
                rows = connection.execute(
                    """
                    SELECT id, session_id, role, content, created_at
                    FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT id, session_id, role, content, created_at
                    FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
                rows = list(reversed(rows))
        return [dict(row) for row in rows]

    def delete_session(self, session_id: str, user_id: str) -> bool:
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT id FROM chat_sessions WHERE id = ? AND user_id = ?",
                (session_id, user_id),
            ).fetchone()
            if exists is None:
                return False
            connection.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            connection.execute("DELETE FROM chat_sessions WHERE id = ? AND user_id = ?", (session_id, user_id))
            connection.commit()
        return True
```

Update `save_learning_record()` and `save_quiz_result()` to return inserted IDs while preserving current call sites:

```python
    def save_learning_record(
        self,
        user_id: str,
        record_text: str,
        learned_topics: list[str],
        weaknesses: list[str],
        summary: str,
    ) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO learning_records(user_id, record_text, learned_topics, weaknesses, summary)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    record_text,
                    json.dumps(learned_topics, ensure_ascii=False),
                    json.dumps(weaknesses, ensure_ascii=False),
                    summary,
                ),
            )
            for topic in weaknesses:
                connection.execute(
                    """
                    INSERT INTO weaknesses(user_id, topic, level, source, mastered)
                    VALUES (?, ?, 1, 'review', 0)
                    ON CONFLICT(user_id, topic) DO UPDATE SET
                        level = MIN(level + 1, 5),
                        source = 'review',
                        mastered = 0,
                        last_seen_at = CURRENT_TIMESTAMP
                    """,
                    (user_id, topic),
                )
            connection.commit()
            return int(cursor.lastrowid)

    def save_quiz_result(self, user_id: str, question: str, answer: str, score: int, feedback: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO quiz_results(user_id, question, answer, score, feedback)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, question, answer, score, feedback),
            )
            connection.commit()
            return int(cursor.lastrowid)
```

Add list/update/delete methods for long-term memory:

```python
    def list_learning_records(self, user_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT id, user_id, record_text, learned_topics, weaknesses, summary, created_at
            FROM learning_records
            WHERE user_id = ?
            ORDER BY id DESC
        """
        params: tuple[Any, ...] = (user_id,)
        if limit is not None:
            query += " LIMIT ?"
            params = (user_id, limit)
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            {
                "id": row["id"],
                "user_id": row["user_id"],
                "record_text": row["record_text"],
                "learned_topics": self._json_list(row["learned_topics"]),
                "weaknesses": self._json_list(row["weaknesses"]),
                "summary": row["summary"] or "",
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def update_learning_record(
        self,
        record_id: int,
        user_id: str,
        record_text: str,
        learned_topics: list[str],
        weaknesses: list[str],
        summary: str,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE learning_records
                SET record_text = ?, learned_topics = ?, weaknesses = ?, summary = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    record_text,
                    json.dumps(learned_topics, ensure_ascii=False),
                    json.dumps(weaknesses, ensure_ascii=False),
                    summary,
                    record_id,
                    user_id,
                ),
            )
            connection.commit()
        return next((item for item in self.list_learning_records(user_id) if item["id"] == record_id), None)

    def delete_learning_record(self, record_id: int, user_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM learning_records WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            )
            connection.commit()
        return cursor.rowcount > 0

    def list_quiz_results(self, user_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT id, user_id, question, answer, score, feedback, created_at
            FROM quiz_results
            WHERE user_id = ?
            ORDER BY id DESC
        """
        params: tuple[Any, ...] = (user_id,)
        if limit is not None:
            query += " LIMIT ?"
            params = (user_id, limit)
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def update_quiz_result(
        self,
        quiz_id: int,
        user_id: str,
        question: str,
        answer: str,
        score: int,
        feedback: str,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE quiz_results
                SET question = ?, answer = ?, score = ?, feedback = ?
                WHERE id = ? AND user_id = ?
                """,
                (question, answer, score, feedback, quiz_id, user_id),
            )
            connection.commit()
        return next((item for item in self.list_quiz_results(user_id) if item["id"] == quiz_id), None)

    def delete_quiz_result(self, quiz_id: int, user_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM quiz_results WHERE id = ? AND user_id = ?",
                (quiz_id, user_id),
            )
            connection.commit()
        return cursor.rowcount > 0

    def list_weaknesses(self, user_id: str, active_only: bool = False, limit: int | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT id, user_id, topic, level, source, mastered, last_seen_at
            FROM weaknesses
            WHERE user_id = ?
        """
        params: tuple[Any, ...] = (user_id,)
        if active_only:
            query += " AND mastered = 0"
        query += " ORDER BY mastered ASC, level DESC, datetime(last_seen_at) DESC, id DESC"
        if limit is not None:
            query += " LIMIT ?"
            params = (*params, limit)
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            {
                "id": row["id"],
                "user_id": row["user_id"],
                "topic": row["topic"],
                "level": row["level"],
                "source": row["source"] or "manual",
                "mastered": bool(row["mastered"]),
                "last_seen_at": row["last_seen_at"],
            }
            for row in rows
        ]

    def save_weakness(self, user_id: str, topic: str, level: int = 1, source: str = "manual", mastered: bool = False) -> dict[str, Any]:
        normalized_level = max(1, min(level, 5))
        mastered_value = 1 if mastered else 0
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO weaknesses(user_id, topic, level, source, mastered)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, topic) DO UPDATE SET
                    level = excluded.level,
                    source = excluded.source,
                    mastered = excluded.mastered,
                    last_seen_at = CURRENT_TIMESTAMP
                """,
                (user_id, topic, normalized_level, source, mastered_value),
            )
            row = connection.execute(
                """
                SELECT id, user_id, topic, level, source, mastered, last_seen_at
                FROM weaknesses
                WHERE user_id = ? AND topic = ?
                """,
                (user_id, topic),
            ).fetchone()
            connection.commit()
        result = self._row_to_dict(row)
        assert result is not None
        result["mastered"] = bool(result["mastered"])
        return result

    def update_weakness(
        self,
        weakness_id: int,
        user_id: str,
        topic: str,
        level: int,
        source: str,
        mastered: bool,
    ) -> dict[str, Any] | None:
        normalized_level = max(1, min(level, 5))
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE weaknesses
                SET topic = ?, level = ?, source = ?, mastered = ?, last_seen_at = CURRENT_TIMESTAMP
                WHERE id = ? AND user_id = ?
                """,
                (topic, normalized_level, source, 1 if mastered else 0, weakness_id, user_id),
            )
            connection.commit()
        return next((item for item in self.list_weaknesses(user_id) if item["id"] == weakness_id), None)

    def delete_weakness(self, weakness_id: int, user_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM weaknesses WHERE id = ? AND user_id = ?",
                (weakness_id, user_id),
            )
            connection.commit()
        return cursor.rowcount > 0
```

Update `get_memory_snapshot()` to return IDs and quiz results while keeping `recent_records` for existing call sites:

```python
    def get_memory_snapshot(self, user_id: str) -> dict[str, Any]:
        profile = self.get_profile(user_id)
        learning_records = self.list_learning_records(user_id, limit=10)
        recent_records = learning_records[:3]
        weaknesses = self.list_weaknesses(user_id, active_only=True, limit=10)
        quiz_results = self.list_quiz_results(user_id, limit=10)
        return {
            "profile": profile,
            "learning_records": learning_records,
            "recent_records": recent_records,
            "weaknesses": weaknesses,
            "quiz_results": quiz_results,
        }
```

- [ ] **Step 5: Run repository tests and verify they pass**

Run:

```bash
uv run pytest tests/test_memory.py -v
```

Expected result: all tests in `tests/test_memory.py` pass.

- [ ] **Step 6: Commit checkpoint if commits are authorized**

```bash
git add app/memory/db.py app/memory/repository.py tests/test_memory.py
git commit -m "feat: persist chat sessions in sqlite"
```

If commits are not authorized in the current session, leave the files unstaged and continue.

---

### Task 2: Prompt context formatting and LangGraph context flow

**Files:**
- Modify: `app/tools/memory.py`
- Modify: `app/agent/state.py`
- Modify: `app/agent/prompts.py`
- Modify: `app/agent/graph.py`
- Test: `tests/test_memory_context.py`

- [ ] **Step 1: Add failing prompt context tests**

Create `tests/test_memory_context.py`:

```python
from pathlib import Path

from app.memory.db import init_database
from app.memory.repository import MemoryRepository
from app.tools.memory import build_memory_context, format_memory_context, format_rag_context


def test_format_memory_context_contains_long_term_and_session_memory(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)
    repo.save_goal("u1", "准备 AI 面试", "2 小时", ["RAG", "Agent"])
    repo.save_learning_record("u1", "我学了 RAG", ["RAG"], ["MRR"], "RAG 已学习，MRR 需要复习。")
    repo.save_quiz_result("u1", "MRR 是什么？", "排序指标", 75, "补充第一个正确结果。")
    repo.save_agent_log("u1", "learn_topic", "rag_retriever", {"query": "x"}, {"chunks": []}, "debug answer")

    context = build_memory_context(
        repo,
        "u1",
        session_messages=[
            {"role": "user", "content": "上一轮问题"},
            {"role": "assistant", "content": "上一轮回答"},
        ],
    )
    rendered = format_memory_context(context)

    assert "用户简介" in rendered
    assert "准备 AI 面试" in rendered
    assert "学习记录" in rendered
    assert "RAG 已学习，MRR 需要复习。" in rendered
    assert "测验结果" in rendered
    assert "75" in rendered
    assert "薄弱点" in rendered
    assert "MRR" in rendered
    assert "当前会话记忆" in rendered
    assert "上一轮问题" in rendered
    assert "debug answer" not in rendered
    assert "agent_logs" not in rendered


def test_format_rag_context_only_uses_current_chunks():
    rendered = format_rag_context(
        [
            {
                "section": "Agent Runtime",
                "source": "data/knowledge/ai_interview.md",
                "score": 0.91,
                "content": "Agent Runtime 负责状态管理和工具调用。",
            }
        ]
    )

    assert "本轮 RAG 检索结果" in rendered
    assert "Agent Runtime" in rendered
    assert "0.91" in rendered
    assert "历史检索" not in rendered


def test_format_rag_context_handles_empty_result():
    assert "知识库中没有找到明确依据" in format_rag_context([])
```

- [ ] **Step 2: Run context tests and verify they fail**

Run:

```bash
uv run pytest tests/test_memory_context.py -v
```

Expected result: import errors or assertion failures for missing `format_memory_context` and `format_rag_context`.

- [ ] **Step 3: Implement memory context formatting**

Replace `app/tools/memory.py` with:

```python
from typing import Any

from app.memory.repository import MemoryRepository


def build_memory_context(
    repo: MemoryRepository,
    user_id: str,
    session_messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    snapshot = repo.get_memory_snapshot(user_id)
    return {
        "long_term_memory": {
            "profile": snapshot.get("profile", {}),
            "learning_records": snapshot.get("learning_records", snapshot.get("recent_records", [])),
            "quiz_results": snapshot.get("quiz_results", []),
            "weaknesses": snapshot.get("weaknesses", []),
        },
        "session_messages": session_messages or [],
    }


def _format_list(items: list[str]) -> str:
    return "、".join(items) if items else "未记录"


def format_memory_context(memory_context: dict[str, Any]) -> str:
    long_term = memory_context.get("long_term_memory", {})
    profile = long_term.get("profile", {})
    records = long_term.get("learning_records", [])
    quizzes = long_term.get("quiz_results", [])
    weaknesses = long_term.get("weaknesses", [])
    session_messages = memory_context.get("session_messages", [])

    profile_text = "\n".join(
        [
            "## 用户简介",
            f"- 学习目标：{profile.get('goal') or '未记录'}",
            f"- 每日学习时间：{profile.get('daily_time') or '未记录'}",
            f"- 关注主题：{_format_list(profile.get('focus_topics', []))}",
        ]
    )

    record_lines = ["## 学习记录"]
    if records:
        for record in records[:10]:
            record_lines.append(
                f"- {record.get('created_at', '未知时间')}：{record.get('summary') or record.get('record_text') or '未记录'}；"
                f"已学：{_format_list(record.get('learned_topics', []))}；"
                f"薄弱：{_format_list(record.get('weaknesses', []))}"
            )
    else:
        record_lines.append("- 未记录")

    quiz_lines = ["## 测验结果"]
    if quizzes:
        for quiz in quizzes[:10]:
            quiz_lines.append(
                f"- {quiz.get('created_at', '未知时间')}：{quiz.get('question', '未记录题目')}；"
                f"得分：{quiz.get('score', '未记录')}；反馈：{quiz.get('feedback') or '未记录'}"
            )
    else:
        quiz_lines.append("- 未记录")

    weakness_lines = ["## 薄弱点"]
    if weaknesses:
        for weakness in weaknesses[:10]:
            mastered_text = "已掌握" if weakness.get("mastered") else "待复习"
            weakness_lines.append(
                f"- {weakness.get('topic', '未命名')}：等级 {weakness.get('level', 1)}，状态 {mastered_text}"
            )
    else:
        weakness_lines.append("- 未记录")

    session_lines = ["## 当前会话记忆"]
    if session_messages:
        for message in session_messages[-20:]:
            role = "用户" if message.get("role") == "user" else "助手"
            session_lines.append(f"- {role}：{message.get('content', '')}")
    else:
        session_lines.append("- 当前会话暂无历史消息")

    return "\n".join([profile_text, "", *record_lines, "", *quiz_lines, "", *weakness_lines, "", *session_lines])


def format_rag_context(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "## 本轮 RAG 检索结果\n- 知识库中没有找到明确依据。"

    lines = ["## 本轮 RAG 检索结果"]
    for index, chunk in enumerate(chunks, start=1):
        lines.append(
            f"{index}. section={chunk.get('section', '未分类')}；"
            f"source={chunk.get('source', 'unknown')}；"
            f"score={chunk.get('score', '未知')}\n"
            f"{chunk.get('content', '')}"
        )
    return "\n\n".join(lines)
```

- [ ] **Step 4: Update state contract**

Modify `app/agent/state.py` so `StudyMateState` includes:

```python
    session_id: str
    session_messages: list[dict[str, Any]]
    memory_context: dict[str, Any]
    prompt_context: str
    rag_context: str
```

Keep existing keys so current graph behavior remains compatible.

- [ ] **Step 5: Update prompts to accept context blocks**

Modify `app/agent/prompts.py`:

```python
SYSTEM_PROMPT = """
你是 StudyMate Agent，一个面向大学生技术学习和面试备考的个性化学习复盘智能体。
你必须基于长期记忆、当前会话记忆和本轮 RAG 检索结果回答，不要编造。
如果知识库中没有明确依据，必须明确说明“知识库中没有找到明确依据”。
不要把执行日志、工具 trace 或历史 RAG 检索内容当作用户记忆。
输出要清晰、可执行；结构化任务必须严格遵守对应 JSON schema。
""".strip()
```

Use these human templates:

```python
def build_learn_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "上下文：\n{prompt_context}\n\n{rag_context}\n\n当前用户问题：{message}\n\n"
                "请基于上下文回答，并在知识库依据不足时明确说明。",
            ),
        ]
    )


def build_plan_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "上下文：\n{prompt_context}\n\n{rag_context}\n\n用户目标：{message}\n\n"
                "请生成阶段化学习计划，只输出符合 StudyPlan schema 的 JSON。",
            ),
        ]
    )


def build_review_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "上下文：\n{prompt_context}\n\n{rag_context}\n\n学习记录：{message}\n初步识别：{signals}\n\n"
                "请提取已学内容、薄弱点、总结和下一步行动，只输出符合 ReviewResult schema 的 JSON。",
            ),
        ]
    )


def build_quiz_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "上下文：\n{prompt_context}\n\n{rag_context}\n\n薄弱点：{weaknesses}\n\n"
                "请优先围绕薄弱点和测验历史生成自测题，只输出符合 QuizSet schema 的 JSON。",
            ),
        ]
    )


def build_grade_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "上下文：\n{prompt_context}\n\n{rag_context}\n\n题目：{question}\n参考要点：{expected_points}\n"
                "用户答案：{answer}\n\n请评分并给出改进建议，只输出符合 GradeResult schema 的 JSON。",
            ),
        ]
    )
```

- [ ] **Step 6: Update graph to retrieve RAG once per turn and pass context to every model node**

Modify `app/agent/graph.py` imports:

```python
from app.tools.memory import build_memory_context, format_memory_context, format_rag_context
```

Update `_build_retrieve_node()` so it also builds prompt context:

```python
def _build_retrieve_node(memory_repo: MemoryRepository, rag_service_factory: RagFactory | None):
    def retrieve_node(state: StudyMateState) -> StudyMateState:
        chunks = rag_service_factory().search(state["message"], top_k=5) if rag_service_factory is not None else []
        memory_context = build_memory_context(
            memory_repo,
            state["user_id"],
            session_messages=state.get("session_messages", []),
        )
        return {
            "retrieved_chunks": chunks,
            "memory_context": memory_context,
            "prompt_context": format_memory_context(memory_context),
            "rag_context": format_rag_context(chunks),
            "traces": [
                {
                    "tool_name": "rag_retriever",
                    "tool_input": {"query": state["message"], "top_k": 5},
                    "tool_output": {"chunks": chunks},
                }
            ],
        }

    return retrieve_node
```

Update all model nodes to pass `prompt_context` and `rag_context`.

Plan node invocation:

```python
plan = invoke_structured_json(
    model,
    build_plan_prompt(),
    StudyPlan,
    {
        "message": state["message"],
        "prompt_context": state.get("prompt_context", ""),
        "rag_context": state.get("rag_context", format_rag_context([])),
    },
)
```

Review node invocation:

```python
result = invoke_structured_json(
    model,
    build_review_prompt(),
    ReviewResult,
    {
        "message": state["message"],
        "signals": signals.model_dump_json(ensure_ascii=False),
        "prompt_context": state.get("prompt_context", ""),
        "rag_context": state.get("rag_context", format_rag_context([])),
    },
)
```

Learn node invocation:

```python
chain = build_learn_prompt() | model | StrOutputParser()
answer = chain.invoke(
    {
        "message": state["message"],
        "prompt_context": state.get("prompt_context", ""),
        "rag_context": state.get("rag_context", format_rag_context(state.get("retrieved_chunks", []))),
    }
)
```

Quiz node weaknesses extraction:

```python
memory_context = state.get("memory_context", {})
long_term_memory = memory_context.get("long_term_memory", {})
weakness_items = long_term_memory.get("weaknesses", [])
weaknesses = [item.get("topic", "") for item in weakness_items if item.get("topic")]
```

Quiz node invocation:

```python
quiz_set = invoke_structured_json(
    model,
    build_quiz_prompt(),
    QuizSet,
    {
        "weaknesses": weaknesses or ["RAG", "Agent", "Memory"],
        "prompt_context": state.get("prompt_context", ""),
        "rag_context": state.get("rag_context", format_rag_context([])),
    },
)
```

Grade node invocation:

```python
result = invoke_structured_json(
    model,
    build_grade_prompt(),
    GradeResult,
    {
        "question": "请评价用户本轮技术回答",
        "expected_points": expected_points,
        "answer": state["message"],
        "prompt_context": state.get("prompt_context", ""),
        "rag_context": state.get("rag_context", format_rag_context([])),
    },
)
```

Update graph assembly so every chat turn passes through `retrieve` before branching to the target node:

```python
def build_studymate_graph(memory_repo: MemoryRepository, rag_service_factory: RagFactory | None = None):
    graph = StateGraph(StudyMateState)
    graph.add_node("route", _build_route_node())
    graph.add_node("retrieve", _build_retrieve_node(memory_repo, rag_service_factory))
    graph.add_node("make_plan", _build_plan_node(memory_repo))
    graph.add_node("learn_topic", _build_learn_node(memory_repo))
    graph.add_node("review_record", _build_review_node(memory_repo))
    graph.add_node("generate_quiz", _build_quiz_node(memory_repo))
    graph.add_node("grade_answer", _build_grade_node(memory_repo))

    graph.add_edge(START, "route")
    graph.add_edge("route", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        _pick_next,
        {
            "make_plan": "make_plan",
            "retrieve": "learn_topic",
            "review_record": "review_record",
            "generate_quiz": "generate_quiz",
            "grade_answer": "grade_answer",
        },
    )
    for node in ["make_plan", "learn_topic", "review_record", "generate_quiz", "grade_answer"]:
        graph.add_edge(node, END)

    return graph.compile(checkpointer=MemorySaver())
```

Keep `_pick_next()` returning `"retrieve"` for `learn_topic`; the conditional map sends `"retrieve"` to `learn_topic`.

- [ ] **Step 7: Run context tests and existing router tests**

Run:

```bash
uv run pytest tests/test_memory_context.py tests/test_router.py -v
```

Expected result: all selected tests pass.

- [ ] **Step 8: Commit checkpoint if commits are authorized**

```bash
git add app/tools/memory.py app/agent/state.py app/agent/prompts.py app/agent/graph.py tests/test_memory_context.py
git commit -m "feat: inject session and long term memory into prompts"
```

If commits are not authorized in the current session, leave the files unstaged and continue.

---

### Task 3: FastAPI session, chat, and long-term memory endpoints

**Files:**
- Modify: `app/agent/schemas.py`
- Modify: `app/api/routes.py`
- Create: `tests/test_api_sessions_memory.py`

- [ ] **Step 1: Add failing API tests with a fake graph**

Create `tests/test_api_sessions_memory.py`:

```python
from pathlib import Path

from fastapi.testclient import TestClient

from app.agent.schemas import IntentType
from app.api import routes
from app.main import app
from app.memory.db import init_database
from app.memory.repository import MemoryRepository


class FakeGraph:
    def invoke(self, state, config):
        assert state["user_id"] == "default"
        assert state["session_id"]
        assert isinstance(state["session_messages"], list)
        assert config["configurable"]["thread_id"] == state["session_id"]
        return {
            "intent": IntentType.LEARN_TOPIC,
            "answer": "这是持久化会话回答。",
            "memory_updated": False,
            "traces": [],
        }


def install_test_repo(tmp_path: Path):
    db_path = tmp_path / "api.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)
    routes.memory_repo = repo
    routes.graph = FakeGraph()
    return repo


def test_sessions_api_create_list_get_delete(tmp_path: Path):
    repo = install_test_repo(tmp_path)
    client = TestClient(app)

    created = client.post("/api/sessions").json()
    assert created["title"]

    sessions = client.get("/api/sessions").json()
    assert sessions[0]["id"] == created["id"]

    detail = client.get(f"/api/sessions/{created['id']}").json()
    assert detail["session"]["id"] == created["id"]
    assert detail["messages"] == []

    repo.add_chat_message(created["id"], "user", "hello")
    deleted = client.delete(f"/api/sessions/{created['id']}")
    assert deleted.status_code == 200
    assert client.get(f"/api/sessions/{created['id']}").status_code == 404


def test_chat_creates_session_and_persists_messages(tmp_path: Path):
    install_test_repo(tmp_path)
    client = TestClient(app)

    response = client.post("/api/chat", json={"message": "Agent Runtime 是什么？", "user_id": "ignored"})

    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == "default"
    assert data["session_id"]
    assert data["answer"] == "这是持久化会话回答。"
    assert [message["role"] for message in data["messages"]] == ["user", "assistant"]
    assert data["messages"][0]["content"] == "Agent Runtime 是什么？"


def test_memory_profile_endpoint_uses_fixed_user(tmp_path: Path):
    install_test_repo(tmp_path)
    client = TestClient(app)

    put_response = client.put(
        "/api/memory/profile",
        json={"goal": "准备 AI 面试", "daily_time": "2 小时", "focus_topics": ["RAG", "Agent"]},
    )
    assert put_response.status_code == 200

    profile = client.get("/api/memory/profile").json()
    assert profile["goal"] == "准备 AI 面试"
    assert profile["focus_topics"] == ["RAG", "Agent"]


def test_memory_records_quizzes_and_weaknesses_crud(tmp_path: Path):
    install_test_repo(tmp_path)
    client = TestClient(app)

    record = client.post(
        "/api/memory/records",
        json={
            "record_text": "我学了 RAG",
            "learned_topics": ["RAG"],
            "weaknesses": ["MRR"],
            "summary": "RAG 已学习。",
        },
    ).json()
    assert record["summary"] == "RAG 已学习。"

    updated_record = client.put(
        f"/api/memory/records/{record['id']}",
        json={
            "record_text": "我学了 RAG 和 Agent",
            "learned_topics": ["RAG", "Agent"],
            "weaknesses": ["NDCG"],
            "summary": "新增 Agent 复习。",
        },
    ).json()
    assert updated_record["summary"] == "新增 Agent 复习。"

    quiz = client.post(
        "/api/memory/quizzes",
        json={"question": "MRR 是什么？", "answer": "排序指标", "score": 70, "feedback": "继续复习。"},
    ).json()
    assert quiz["score"] == 70

    weakness = client.post(
        "/api/memory/weaknesses",
        json={"topic": "Function Calling", "level": 3, "source": "manual", "mastered": False},
    ).json()
    assert weakness["topic"] == "Function Calling"

    assert client.delete(f"/api/memory/records/{record['id']}").status_code == 200
    assert client.delete(f"/api/memory/quizzes/{quiz['id']}").status_code == 200
    assert client.delete(f"/api/memory/weaknesses/{weakness['id']}").status_code == 200
```

- [ ] **Step 2: Run API tests and verify they fail**

Run:

```bash
uv run pytest tests/test_api_sessions_memory.py -v
```

Expected result: failures for missing routes or missing `session_id` / `messages` fields.

- [ ] **Step 3: Update chat schemas**

Modify `app/agent/schemas.py`:

```python
class ChatMessage(BaseModel):
    id: int | None = None
    session_id: str | None = None
    role: str
    content: str
    created_at: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    user_id: str | None = None


class ChatResponse(BaseModel):
    user_id: str
    session_id: str
    intent: IntentType
    answer: str
    memory_updated: bool = False
    messages: list[ChatMessage] = Field(default_factory=list)
    traces: list[ToolTrace] = Field(default_factory=list)
```

Keeping optional `user_id` accepts older clients while the route always uses the fixed user.

- [ ] **Step 4: Add request models and helper functions to routes**

Modify `app/api/routes.py` imports:

```python
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
```

Update schema import:

```python
from app.agent.schemas import ChatMessage, ChatRequest, ChatResponse, ToolTrace
```

Add constants and request models after `router = APIRouter(prefix="/api")`:

```python
DEFAULT_USER_ID = "default"
SESSION_MEMORY_LIMIT = 20


class ProfileUpdate(BaseModel):
    goal: str = ""
    daily_time: str = ""
    focus_topics: list[str] = Field(default_factory=list)


class LearningRecordPayload(BaseModel):
    record_text: str = Field(min_length=1)
    learned_topics: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    summary: str = ""


class QuizResultPayload(BaseModel):
    question: str = Field(min_length=1)
    answer: str = ""
    score: int = Field(default=0, ge=0, le=100)
    feedback: str = ""


class WeaknessPayload(BaseModel):
    topic: str = Field(min_length=1)
    level: int = Field(default=1, ge=1, le=5)
    source: str = "manual"
    mastered: bool = False


def _require_session(session_id: str) -> dict[str, Any]:
    session = memory_repo.get_session(session_id, DEFAULT_USER_ID)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def _session_with_messages(session_id: str) -> dict[str, Any]:
    session = _require_session(session_id)
    return {"session": session, "messages": memory_repo.get_chat_messages(session_id)}
```

- [ ] **Step 5: Implement session routes**

Add these routes before `/chat`:

```python
@router.get("/sessions")
def list_sessions() -> list[dict[str, Any]]:
    return memory_repo.list_sessions(DEFAULT_USER_ID)


@router.post("/sessions")
def create_session() -> dict[str, Any]:
    return memory_repo.create_session(DEFAULT_USER_ID)


@router.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    return _session_with_messages(session_id)


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, bool]:
    deleted = memory_repo.delete_session(session_id, DEFAULT_USER_ID)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True}
```

- [ ] **Step 6: Update chat route to persist messages**

Replace the current `chat()` function with:

```python
@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    session = memory_repo.get_session(request.session_id, DEFAULT_USER_ID) if request.session_id else None
    if session is None:
        session = memory_repo.create_session(DEFAULT_USER_ID)

    session_id = session["id"]
    memory_repo.add_chat_message(session_id, "user", request.message)
    session_messages = memory_repo.get_chat_messages(session_id, limit=SESSION_MEMORY_LIMIT)

    state = {
        "user_id": DEFAULT_USER_ID,
        "session_id": session_id,
        "message": request.message,
        "session_messages": session_messages,
    }
    result = graph.invoke(state, config={"configurable": {"thread_id": session_id}})
    traces = [ToolTrace(**trace) for trace in result.get("traces", [])]
    for trace in traces:
        memory_repo.save_agent_log(
            user_id=DEFAULT_USER_ID,
            intent=str(result["intent"]),
            tool_name=trace.tool_name,
            tool_input=trace.tool_input,
            tool_output=trace.tool_output,
            final_answer=result["answer"],
        )

    memory_repo.add_chat_message(session_id, "assistant", result["answer"])
    messages = [ChatMessage(**message) for message in memory_repo.get_chat_messages(session_id)]
    return ChatResponse(
        user_id=DEFAULT_USER_ID,
        session_id=session_id,
        intent=result["intent"],
        answer=result["answer"],
        memory_updated=result.get("memory_updated", False),
        messages=messages,
        traces=traces,
    )
```

- [ ] **Step 7: Implement long-term memory routes**

Replace the existing `/memory` endpoint and keep `/logs` unchanged for backend diagnostics:

```python
@router.get("/memory")
def memory() -> dict[str, Any]:
    return memory_repo.get_memory_snapshot(DEFAULT_USER_ID)


@router.get("/memory/profile")
def get_profile() -> dict[str, Any]:
    return memory_repo.get_profile(DEFAULT_USER_ID)


@router.put("/memory/profile")
def update_profile(payload: ProfileUpdate) -> dict[str, Any]:
    memory_repo.save_goal(DEFAULT_USER_ID, payload.goal, payload.daily_time, payload.focus_topics)
    return memory_repo.get_profile(DEFAULT_USER_ID)


@router.get("/memory/records")
def list_records() -> list[dict[str, Any]]:
    return memory_repo.list_learning_records(DEFAULT_USER_ID)


@router.post("/memory/records")
def create_record(payload: LearningRecordPayload) -> dict[str, Any]:
    record_id = memory_repo.save_learning_record(
        DEFAULT_USER_ID,
        payload.record_text,
        payload.learned_topics,
        payload.weaknesses,
        payload.summary,
    )
    return next(item for item in memory_repo.list_learning_records(DEFAULT_USER_ID) if item["id"] == record_id)


@router.put("/memory/records/{record_id}")
def update_record(record_id: int, payload: LearningRecordPayload) -> dict[str, Any]:
    record = memory_repo.update_learning_record(
        record_id,
        DEFAULT_USER_ID,
        payload.record_text,
        payload.learned_topics,
        payload.weaknesses,
        payload.summary,
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Learning record not found")
    return record


@router.delete("/memory/records/{record_id}")
def delete_record(record_id: int) -> dict[str, bool]:
    if not memory_repo.delete_learning_record(record_id, DEFAULT_USER_ID):
        raise HTTPException(status_code=404, detail="Learning record not found")
    return {"deleted": True}


@router.get("/memory/quizzes")
def list_quizzes() -> list[dict[str, Any]]:
    return memory_repo.list_quiz_results(DEFAULT_USER_ID)


@router.post("/memory/quizzes")
def create_quiz(payload: QuizResultPayload) -> dict[str, Any]:
    quiz_id = memory_repo.save_quiz_result(
        DEFAULT_USER_ID,
        payload.question,
        payload.answer,
        payload.score,
        payload.feedback,
    )
    return next(item for item in memory_repo.list_quiz_results(DEFAULT_USER_ID) if item["id"] == quiz_id)


@router.put("/memory/quizzes/{quiz_id}")
def update_quiz(quiz_id: int, payload: QuizResultPayload) -> dict[str, Any]:
    quiz = memory_repo.update_quiz_result(
        quiz_id,
        DEFAULT_USER_ID,
        payload.question,
        payload.answer,
        payload.score,
        payload.feedback,
    )
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz result not found")
    return quiz


@router.delete("/memory/quizzes/{quiz_id}")
def delete_quiz(quiz_id: int) -> dict[str, bool]:
    if not memory_repo.delete_quiz_result(quiz_id, DEFAULT_USER_ID):
        raise HTTPException(status_code=404, detail="Quiz result not found")
    return {"deleted": True}


@router.get("/memory/weaknesses")
def list_weaknesses() -> list[dict[str, Any]]:
    return memory_repo.list_weaknesses(DEFAULT_USER_ID)


@router.post("/memory/weaknesses")
def create_weakness(payload: WeaknessPayload) -> dict[str, Any]:
    return memory_repo.save_weakness(
        DEFAULT_USER_ID,
        payload.topic,
        payload.level,
        payload.source,
        payload.mastered,
    )


@router.put("/memory/weaknesses/{weakness_id}")
def update_weakness(weakness_id: int, payload: WeaknessPayload) -> dict[str, Any]:
    weakness = memory_repo.update_weakness(
        weakness_id,
        DEFAULT_USER_ID,
        payload.topic,
        payload.level,
        payload.source,
        payload.mastered,
    )
    if weakness is None:
        raise HTTPException(status_code=404, detail="Weakness not found")
    return weakness


@router.delete("/memory/weaknesses/{weakness_id}")
def delete_weakness(weakness_id: int) -> dict[str, bool]:
    if not memory_repo.delete_weakness(weakness_id, DEFAULT_USER_ID):
        raise HTTPException(status_code=404, detail="Weakness not found")
    return {"deleted": True}
```

Update `/logs` to ignore query user IDs:

```python
@router.get("/logs")
def logs() -> list[dict[str, Any]]:
    return memory_repo.get_agent_logs(DEFAULT_USER_ID)
```

- [ ] **Step 8: Run API tests**

Run:

```bash
uv run pytest tests/test_api_sessions_memory.py -v
```

Expected result: all API tests pass.

- [ ] **Step 9: Commit checkpoint if commits are authorized**

```bash
git add app/agent/schemas.py app/api/routes.py tests/test_api_sessions_memory.py
git commit -m "feat: add session and memory api endpoints"
```

If commits are not authorized in the current session, leave the files unstaged and continue.

---

### Task 4: Streamlit three-column UI with persistent session selection and long-term memory CRUD

**Files:**
- Replace: `web/streamlit_app.py`

- [ ] **Step 1: Replace Streamlit app structure**

Replace `web/streamlit_app.py` with a three-column app using helper functions. The implementation should use these exact endpoint names and fixed user behavior:

```python
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="StudyMate Agent", page_icon="📚", layout="wide")
st.title("📚 StudyMate Agent")
st.caption("基于 LangChain 与 LangGraph 的个性化学习复盘智能体")


def api_get(path: str):
    response = requests.get(f"{API_BASE}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict | None = None, timeout: int = 30):
    response = requests.post(f"{API_BASE}{path}", json=payload or {}, timeout=timeout)
    response.raise_for_status()
    return response.json()


def api_put(path: str, payload: dict):
    response = requests.put(f"{API_BASE}{path}", json=payload, timeout=10)
    response.raise_for_status()
    return response.json()


def api_delete(path: str):
    response = requests.delete(f"{API_BASE}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def load_sessions() -> list[dict]:
    try:
        return api_get("/api/sessions")
    except Exception as exc:  # noqa: BLE001
        st.sidebar.warning(f"会话加载失败：{exc}")
        return []


def ensure_active_session(sessions: list[dict]) -> str | None:
    active = st.session_state.get("active_session_id")
    session_ids = {session["id"] for session in sessions}
    if active in session_ids:
        return active
    if sessions:
        st.session_state.active_session_id = sessions[0]["id"]
        return sessions[0]["id"]
    return None


def load_messages(session_id: str | None) -> list[dict]:
    if not session_id:
        return []
    try:
        return api_get(f"/api/sessions/{session_id}")["messages"]
    except Exception as exc:  # noqa: BLE001
        st.warning(f"当前会话加载失败：{exc}")
        return []


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.replace("，", ",").split(",") if item.strip()]
```

- [ ] **Step 2: Implement left session column**

Add:

```python
def render_sessions_column() -> list[dict]:
    st.subheader("对话记录")
    if st.button("➕ 新建会话", use_container_width=True):
        try:
            session = api_post("/api/sessions")
            st.session_state.active_session_id = session["id"]
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"新建会话失败：{exc}")

    sessions = load_sessions()
    active_session_id = ensure_active_session(sessions)
    if not sessions:
        st.info("暂无对话记录，发送消息后会自动创建。")
        return []

    for session in sessions:
        label = session.get("title") or session.get("created_at") or session["id"]
        button_type = "primary" if session["id"] == active_session_id else "secondary"
        if st.button(label, key=f"open-{session['id']}", use_container_width=True, type=button_type):
            st.session_state.active_session_id = session["id"]
            st.rerun()
        if st.button("删除", key=f"delete-{session['id']}", use_container_width=True):
            try:
                api_delete(f"/api/sessions/{session['id']}")
                if st.session_state.get("active_session_id") == session["id"]:
                    st.session_state.active_session_id = None
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"删除会话失败：{exc}")
    return sessions
```

- [ ] **Step 3: Implement center chat column**

Add:

```python
def render_chat_column(active_session_id: str | None) -> None:
    st.subheader("Agent 对话")
    messages = load_messages(active_session_id)
    for item in messages:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    user_input = st.chat_input("输入学习目标、知识点问题、复盘记录或自测请求")
    if user_input:
        payload = {"message": user_input, "session_id": active_session_id}
        try:
            data = api_post("/api/chat", payload, timeout=120)
            st.session_state.active_session_id = data["session_id"]
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"请求失败：{exc}\n\n请确认 FastAPI 服务已启动，并且 .env 已配置真实模型凭据。")
```

This column never calls `/api/logs`.

- [ ] **Step 4: Implement right long-term memory column**

Add profile editor:

```python
def render_profile_section() -> None:
    st.markdown("### 用户简介")
    try:
        profile = api_get("/api/memory/profile")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"用户简介加载失败：{exc}")
        return

    with st.form("profile-form"):
        goal = st.text_input("学习目标", value=profile.get("goal", ""))
        daily_time = st.text_input("每日学习时间", value=profile.get("daily_time", ""))
        focus_topics = st.text_input("关注主题（逗号分隔）", value="、".join(profile.get("focus_topics", [])))
        submitted = st.form_submit_button("保存用户简介")
        if submitted:
            try:
                api_put(
                    "/api/memory/profile",
                    {"goal": goal, "daily_time": daily_time, "focus_topics": split_csv(focus_topics)},
                )
                st.success("用户简介已保存")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"保存失败：{exc}")
```

Add learning records editor:

```python
def render_records_section() -> None:
    st.markdown("### 学习记录")
    try:
        records = api_get("/api/memory/records")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"学习记录加载失败：{exc}")
        return

    with st.expander("新增学习记录"):
        with st.form("new-record-form"):
            record_text = st.text_area("原始记录")
            learned_topics = st.text_input("已学主题（逗号分隔）")
            weaknesses = st.text_input("薄弱点（逗号分隔）")
            summary = st.text_area("总结")
            if st.form_submit_button("新增记录"):
                try:
                    api_post(
                        "/api/memory/records",
                        {
                            "record_text": record_text,
                            "learned_topics": split_csv(learned_topics),
                            "weaknesses": split_csv(weaknesses),
                            "summary": summary,
                        },
                    )
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"新增失败：{exc}")

    for record in records:
        with st.expander(f"{record.get('created_at', '未知时间')} · {record.get('summary') or record.get('record_text')}"):
            with st.form(f"record-form-{record['id']}"):
                record_text = st.text_area("原始记录", value=record.get("record_text", ""), key=f"record-text-{record['id']}")
                learned_topics = st.text_input("已学主题", value="、".join(record.get("learned_topics", [])), key=f"record-learned-{record['id']}")
                weaknesses = st.text_input("薄弱点", value="、".join(record.get("weaknesses", [])), key=f"record-weak-{record['id']}")
                summary = st.text_area("总结", value=record.get("summary", ""), key=f"record-summary-{record['id']}")
                save = st.form_submit_button("保存")
                if save:
                    api_put(
                        f"/api/memory/records/{record['id']}",
                        {
                            "record_text": record_text,
                            "learned_topics": split_csv(learned_topics),
                            "weaknesses": split_csv(weaknesses),
                            "summary": summary,
                        },
                    )
                    st.rerun()
            if st.button("删除学习记录", key=f"delete-record-{record['id']}"):
                api_delete(f"/api/memory/records/{record['id']}")
                st.rerun()
```

Add quiz and weakness editors:

```python
def render_quizzes_section() -> None:
    st.markdown("### 测验结果")
    try:
        quizzes = api_get("/api/memory/quizzes")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"测验结果加载失败：{exc}")
        return

    with st.expander("新增测验结果"):
        with st.form("new-quiz-form"):
            question = st.text_input("题目")
            answer = st.text_area("答案")
            score = st.number_input("得分", min_value=0, max_value=100, value=0)
            feedback = st.text_area("反馈")
            if st.form_submit_button("新增测验结果"):
                api_post("/api/memory/quizzes", {"question": question, "answer": answer, "score": score, "feedback": feedback})
                st.rerun()

    for quiz in quizzes:
        with st.expander(f"{quiz.get('created_at', '未知时间')} · {quiz.get('score', 0)} 分 · {quiz.get('question', '')}"):
            with st.form(f"quiz-form-{quiz['id']}"):
                question = st.text_input("题目", value=quiz.get("question", ""), key=f"quiz-question-{quiz['id']}")
                answer = st.text_area("答案", value=quiz.get("answer", ""), key=f"quiz-answer-{quiz['id']}")
                score = st.number_input("得分", min_value=0, max_value=100, value=int(quiz.get("score") or 0), key=f"quiz-score-{quiz['id']}")
                feedback = st.text_area("反馈", value=quiz.get("feedback", ""), key=f"quiz-feedback-{quiz['id']}")
                if st.form_submit_button("保存"):
                    api_put(f"/api/memory/quizzes/{quiz['id']}", {"question": question, "answer": answer, "score": score, "feedback": feedback})
                    st.rerun()
            if st.button("删除测验结果", key=f"delete-quiz-{quiz['id']}"):
                api_delete(f"/api/memory/quizzes/{quiz['id']}")
                st.rerun()


def render_weaknesses_section() -> None:
    st.markdown("### 薄弱点")
    try:
        weaknesses = api_get("/api/memory/weaknesses")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"薄弱点加载失败：{exc}")
        return

    with st.expander("新增薄弱点"):
        with st.form("new-weakness-form"):
            topic = st.text_input("主题")
            level = st.slider("薄弱等级", min_value=1, max_value=5, value=1)
            source = st.text_input("来源", value="manual")
            mastered = st.checkbox("已掌握")
            if st.form_submit_button("新增薄弱点"):
                api_post("/api/memory/weaknesses", {"topic": topic, "level": level, "source": source, "mastered": mastered})
                st.rerun()

    for weakness in weaknesses:
        status = "已掌握" if weakness.get("mastered") else "待复习"
        with st.expander(f"{weakness.get('topic')} · 等级 {weakness.get('level')} · {status}"):
            with st.form(f"weakness-form-{weakness['id']}"):
                topic = st.text_input("主题", value=weakness.get("topic", ""), key=f"weak-topic-{weakness['id']}")
                level = st.slider("薄弱等级", min_value=1, max_value=5, value=int(weakness.get("level") or 1), key=f"weak-level-{weakness['id']}")
                source = st.text_input("来源", value=weakness.get("source", "manual"), key=f"weak-source-{weakness['id']}")
                mastered = st.checkbox("已掌握", value=bool(weakness.get("mastered")), key=f"weak-mastered-{weakness['id']}")
                if st.form_submit_button("保存"):
                    api_put(f"/api/memory/weaknesses/{weakness['id']}", {"topic": topic, "level": level, "source": source, "mastered": mastered})
                    st.rerun()
            if st.button("删除薄弱点", key=f"delete-weakness-{weakness['id']}"):
                api_delete(f"/api/memory/weaknesses/{weakness['id']}")
                st.rerun()
```

Add main render function:

```python
def render_memory_column() -> None:
    st.subheader("长期记忆")
    render_profile_section()
    render_records_section()
    render_quizzes_section()
    render_weaknesses_section()


left, center, right = st.columns([1, 2, 1.35])

with left:
    sessions = render_sessions_column()

active_session_id = ensure_active_session(sessions)

with center:
    render_chat_column(active_session_id)

with right:
    render_memory_column()
```

- [ ] **Step 5: Run syntax check for Streamlit app**

Run:

```bash
uv run python -m py_compile web/streamlit_app.py
```

Expected result: command exits successfully with no output.

- [ ] **Step 6: Commit checkpoint if commits are authorized**

```bash
git add web/streamlit_app.py
git commit -m "feat: add persistent session streamlit ui"
```

If commits are not authorized in the current session, leave the file unstaged and continue.

---

### Task 5: Full verification and final cleanup

**Files:**
- Verify: all modified source and tests
- Inspect: `git diff`

- [ ] **Step 1: Run non-integration tests**

Run:

```bash
uv run pytest -m "not integration" -v
```

Expected result: all non-integration tests pass. Integration tests are not run because they require real LLM and embedding credentials.

- [ ] **Step 2: Run Streamlit syntax check**

Run:

```bash
uv run python -m py_compile web/streamlit_app.py
```

Expected result: command exits successfully with no output.

- [ ] **Step 3: Review working tree diff**

Run:

```bash
git diff -- app/memory/db.py app/memory/repository.py app/agent/schemas.py app/agent/state.py app/tools/memory.py app/agent/prompts.py app/agent/graph.py app/api/routes.py web/streamlit_app.py tests/test_memory.py tests/test_memory_context.py tests/test_api_sessions_memory.py
```

Expected result: diff only contains the planned schema, repository, API, prompt, graph, UI, and test changes. Existing user-edited `docs/resume-description.md` remains untouched.

- [ ] **Step 4: Manual runtime check with real credentials**

Run backend:

```bash
uv run uvicorn app.main:app --reload
```

Run frontend in another terminal:

```bash
uv run streamlit run web/streamlit_app.py
```

Manual acceptance checks:

1. Create a new session from the left column.
2. Send a message in the center column.
3. Refresh the page and verify the same session's messages still display.
4. Create a second session and verify the left list is ordered newest first.
5. Click the older session and verify its messages load.
6. Confirm the page does not render execution logs.
7. Add, edit, and delete one item in each long-term memory section: user profile, learning records, quiz results, weaknesses.
8. Ask a knowledge question and confirm the response uses current session memory, database long-term memory, and current-turn RAG context.

- [ ] **Step 5: Optional commit checkpoint if commits are authorized**

```bash
git add app tests web
git commit -m "feat: add persistent sessions and long term memory ui"
```

If commits are not authorized in the current session, do not commit.

---

## Self-review

- Spec coverage: sessions, click-to-load, current-session memory, fixed user ID, long-term memory CRUD, prompt context, current-turn-only RAG, refresh persistence, and log removal are covered by Tasks 1-4.
- Test coverage: repository persistence and CRUD are covered in Task 1; context rendering is covered in Task 2; API session/chat/memory behavior is covered in Task 3; Streamlit syntax and manual UI behavior are covered in Tasks 4-5.
- Type consistency: `ChatRequest.session_id`, `ChatResponse.session_id`, `ChatResponse.messages`, `StudyMateState.session_messages`, repository method names, and route payload names are consistent across the plan.
- Scope: multi-user auth, streaming, rerank, and external per-session JSON files remain outside this implementation.
