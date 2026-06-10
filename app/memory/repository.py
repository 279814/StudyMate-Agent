import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


class MemoryRepository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    @staticmethod
    def _json_list(value: str | None) -> list[Any]:
        if not value:
            return []
        data = json.loads(value)
        return data if isinstance(data, list) else []

    @staticmethod
    def _session_title(title: str | None) -> str:
        if title and title.strip():
            return title.strip()
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _upsert_review_weakness(connection: sqlite3.Connection, user_id: str, topic: str) -> None:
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

    @staticmethod
    def _ensure_active_weakness(connection: sqlite3.Connection, user_id: str, topic: str) -> None:
        connection.execute(
            """
            INSERT INTO weaknesses(user_id, topic, level, source, mastered)
            VALUES (?, ?, 1, 'review', 0)
            ON CONFLICT(user_id, topic) DO UPDATE SET
                mastered = 0,
                last_seen_at = CURRENT_TIMESTAMP
            """,
            (user_id, topic),
        )

    def _mark_unreferenced_weaknesses_mastered(
        self,
        connection: sqlite3.Connection,
        user_id: str,
        topics: set[str],
    ) -> None:
        if not topics:
            return
        rows = connection.execute(
            """
            SELECT weaknesses
            FROM learning_records
            WHERE user_id = ? AND weaknesses IS NOT NULL
            """,
            (user_id,),
        ).fetchall()
        referenced_topics = set()
        for row in rows:
            referenced_topics.update(self._json_list(row["weaknesses"]))
        for topic in topics - referenced_topics:
            connection.execute(
                """
                UPDATE weaknesses
                SET mastered = 1, last_seen_at = CURRENT_TIMESTAMP
                WHERE user_id = ? AND topic = ?
                """,
                (user_id, topic),
            )

    def save_goal(self, user_id: str, goal: str, daily_time: str, focus_topics: list[str]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO user_profile(user_id, goal, daily_time, focus_topics)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    goal = excluded.goal,
                    daily_time = excluded.daily_time,
                    focus_topics = excluded.focus_topics,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, goal, daily_time, json.dumps(focus_topics, ensure_ascii=False)),
            )
            connection.commit()

    def get_profile(self, user_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT user_id, goal, daily_time, focus_topics FROM user_profile WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return {"user_id": user_id, "goal": "", "daily_time": "", "focus_topics": []}
        return {
            "user_id": row["user_id"],
            "goal": row["goal"] or "",
            "daily_time": row["daily_time"] or "",
            "focus_topics": self._json_list(row["focus_topics"]),
        }

    def create_session(self, user_id: str, title: str | None = None) -> dict[str, Any]:
        session_id = str(uuid4())
        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO chat_sessions(id, user_id, title)
                VALUES (?, ?, ?)
                RETURNING id, user_id, title, created_at, updated_at
                """,
                (session_id, user_id, self._session_title(title)),
            ).fetchone()
            connection.commit()
        return self._row_to_dict(row)

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, user_id, title, created_at, updated_at
                FROM chat_sessions
                WHERE user_id = ?
                ORDER BY datetime(created_at) DESC, rowid DESC
                """,
                (user_id,),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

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
        return self._row_to_dict(row) if row is not None else None

    def update_session(self, session_id: str, user_id: str, title: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE chat_sessions
                SET title = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND user_id = ?
                RETURNING id, user_id, title, created_at, updated_at
                """,
                (title, session_id, user_id),
            ).fetchone()
            connection.commit()
        return self._row_to_dict(row) if row is not None else None

    def add_chat_message(self, session_id: str, role: str, content: str) -> dict[str, Any]:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO chat_messages(session_id, role, content)
                VALUES (?, ?, ?)
                RETURNING id, session_id, role, content, created_at
                """,
                (session_id, role, content),
            ).fetchone()
            connection.execute(
                """
                UPDATE chat_sessions
                SET updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (session_id,),
            )
            connection.commit()
        return self._row_to_dict(row)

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
                    FROM (
                        SELECT id, session_id, role, content, created_at
                        FROM chat_messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    (session_id, limit),
                ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def delete_session(self, session_id: str, user_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_sessions WHERE id = ? AND user_id = ?",
                (session_id, user_id),
            )
            connection.commit()
        return cursor.rowcount > 0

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
            record_id = cursor.lastrowid
            for topic in weaknesses:
                self._upsert_review_weakness(connection, user_id, topic)
            connection.commit()
        return int(record_id)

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
        records = []
        for row in rows:
            record = self._row_to_dict(row)
            record["learned_topics"] = self._json_list(record.get("learned_topics"))
            record["weaknesses"] = self._json_list(record.get("weaknesses"))
            records.append(record)
        return records

    def update_learning_record(
        self,
        record_id: int,
        user_id: str,
        record_text: str | None = None,
        learned_topics: list[str] | None = None,
        weaknesses: list[str] | None = None,
        summary: str | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            current = connection.execute(
                """
                SELECT id, user_id, record_text, learned_topics, weaknesses, summary, created_at
                FROM learning_records
                WHERE id = ? AND user_id = ?
                """,
                (record_id, user_id),
            ).fetchone()
            if current is None:
                return None
            old_weaknesses = set(self._json_list(current["weaknesses"]))
            new_weaknesses = old_weaknesses if weaknesses is None else set(weaknesses)
            connection.execute(
                """
                UPDATE learning_records
                SET record_text = ?, learned_topics = ?, weaknesses = ?, summary = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    current["record_text"] if record_text is None else record_text,
                    current["learned_topics"]
                    if learned_topics is None
                    else json.dumps(learned_topics, ensure_ascii=False),
                    current["weaknesses"] if weaknesses is None else json.dumps(weaknesses, ensure_ascii=False),
                    current["summary"] if summary is None else summary,
                    record_id,
                    user_id,
                ),
            )
            if weaknesses is not None:
                for topic in new_weaknesses - old_weaknesses:
                    self._upsert_review_weakness(connection, user_id, topic)
                for topic in new_weaknesses & old_weaknesses:
                    self._ensure_active_weakness(connection, user_id, topic)
                self._mark_unreferenced_weaknesses_mastered(
                    connection,
                    user_id,
                    old_weaknesses - new_weaknesses,
                )
            row = connection.execute(
                """
                SELECT id, user_id, record_text, learned_topics, weaknesses, summary, created_at
                FROM learning_records
                WHERE id = ? AND user_id = ?
                """,
                (record_id, user_id),
            ).fetchone()
            connection.commit()
        record = self._row_to_dict(row)
        record["learned_topics"] = self._json_list(record.get("learned_topics"))
        record["weaknesses"] = self._json_list(record.get("weaknesses"))
        return record

    def delete_learning_record(self, record_id: int, user_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT weaknesses FROM learning_records WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            ).fetchone()
            if row is None:
                return False
            old_weaknesses = set(self._json_list(row["weaknesses"]))
            cursor = connection.execute(
                "DELETE FROM learning_records WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            )
            self._mark_unreferenced_weaknesses_mastered(connection, user_id, old_weaknesses)
            connection.commit()
        return cursor.rowcount > 0

    def save_quiz_result(self, user_id: str, question: str, answer: str, score: int, feedback: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO quiz_results(user_id, question, answer, score, feedback)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, question, answer, score, feedback),
            )
            quiz_id = cursor.lastrowid
            connection.commit()
        return int(quiz_id)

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
        return [self._row_to_dict(row) for row in rows]

    def update_quiz_result(
        self,
        quiz_id: int,
        user_id: str,
        question: str | None = None,
        answer: str | None = None,
        score: int | None = None,
        feedback: str | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            current = connection.execute(
                """
                SELECT id, user_id, question, answer, score, feedback, created_at
                FROM quiz_results
                WHERE id = ? AND user_id = ?
                """,
                (quiz_id, user_id),
            ).fetchone()
            if current is None:
                return None
            connection.execute(
                """
                UPDATE quiz_results
                SET question = ?, answer = ?, score = ?, feedback = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    current["question"] if question is None else question,
                    current["answer"] if answer is None else answer,
                    current["score"] if score is None else score,
                    current["feedback"] if feedback is None else feedback,
                    quiz_id,
                    user_id,
                ),
            )
            row = connection.execute(
                """
                SELECT id, user_id, question, answer, score, feedback, created_at
                FROM quiz_results
                WHERE id = ? AND user_id = ?
                """,
                (quiz_id, user_id),
            ).fetchone()
            connection.commit()
        return self._row_to_dict(row)

    def delete_quiz_result(self, quiz_id: int, user_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM quiz_results WHERE id = ? AND user_id = ?",
                (quiz_id, user_id),
            )
            connection.commit()
        return cursor.rowcount > 0

    def list_weaknesses(
        self,
        user_id: str,
        active_only: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT id, user_id, topic, level, source, last_seen_at, mastered
            FROM weaknesses
            WHERE user_id = ?
        """
        params: tuple[Any, ...] = (user_id,)
        if active_only:
            query += " AND mastered = 0"
        query += " ORDER BY level DESC, last_seen_at DESC, id DESC"
        if limit is not None:
            query += " LIMIT ?"
            params = (*params, limit)
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        weaknesses = []
        for row in rows:
            weakness = self._row_to_dict(row)
            weakness["mastered"] = bool(weakness["mastered"])
            weaknesses.append(weakness)
        return weaknesses

    def save_weakness(
        self,
        user_id: str,
        topic: str,
        level: int = 1,
        source: str = "manual",
        mastered: bool = False,
    ) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO weaknesses(user_id, topic, level, source, mastered)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, topic) DO UPDATE SET
                    level = excluded.level,
                    source = excluded.source,
                    mastered = excluded.mastered,
                    last_seen_at = CURRENT_TIMESTAMP
                RETURNING id, user_id, topic, level, source, last_seen_at, mastered
                """,
                (user_id, topic, level, source, int(mastered)),
            ).fetchone()
            connection.commit()
        weakness = self._row_to_dict(row)
        weakness["mastered"] = bool(weakness["mastered"])
        return weakness

    def update_weakness(
        self,
        weakness_id: int,
        user_id: str,
        topic: str | None = None,
        level: int | None = None,
        source: str | None = None,
        mastered: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            current = connection.execute(
                """
                SELECT id, user_id, topic, level, source, last_seen_at, mastered
                FROM weaknesses
                WHERE id = ? AND user_id = ?
                """,
                (weakness_id, user_id),
            ).fetchone()
            if current is None:
                return None
            connection.execute(
                """
                UPDATE weaknesses
                SET topic = ?, level = ?, source = ?, mastered = ?, last_seen_at = CURRENT_TIMESTAMP
                WHERE id = ? AND user_id = ?
                """,
                (
                    current["topic"] if topic is None else topic,
                    current["level"] if level is None else level,
                    current["source"] if source is None else source,
                    current["mastered"] if mastered is None else int(mastered),
                    weakness_id,
                    user_id,
                ),
            )
            row = connection.execute(
                """
                SELECT id, user_id, topic, level, source, last_seen_at, mastered
                FROM weaknesses
                WHERE id = ? AND user_id = ?
                """,
                (weakness_id, user_id),
            ).fetchone()
            connection.commit()
        weakness = self._row_to_dict(row)
        weakness["mastered"] = bool(weakness["mastered"])
        return weakness

    def delete_weakness(self, weakness_id: int, user_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM weaknesses WHERE id = ? AND user_id = ?",
                (weakness_id, user_id),
            )
            connection.commit()
        return cursor.rowcount > 0

    def get_memory_snapshot(self, user_id: str) -> dict[str, Any]:
        profile = self.get_profile(user_id)
        learning_records = self.list_learning_records(user_id, limit=10)
        weaknesses = self.list_weaknesses(user_id, active_only=True, limit=10)
        quiz_results = self.list_quiz_results(user_id, limit=10)
        return {
            "profile": profile,
            "learning_records": learning_records,
            "recent_records": learning_records[:3],
            "weaknesses": weaknesses,
            "quiz_results": quiz_results,
        }

    def save_agent_log(
        self,
        user_id: str,
        intent: str,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_output: dict[str, Any],
        final_answer: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO agent_logs(user_id, intent, tool_name, tool_input, tool_output, final_answer)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    intent,
                    tool_name,
                    json.dumps(tool_input, ensure_ascii=False),
                    json.dumps(tool_output, ensure_ascii=False),
                    final_answer,
                ),
            )
            connection.commit()

    def get_agent_logs(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT intent, tool_name, tool_input, tool_output, final_answer, created_at
                FROM agent_logs
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "intent": row["intent"],
                "tool_name": row["tool_name"],
                "tool_input": json.loads(row["tool_input"] or "{}"),
                "tool_output": json.loads(row["tool_output"] or "{}"),
                "final_answer": row["final_answer"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]
