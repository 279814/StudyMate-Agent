import json
import sqlite3
from pathlib import Path
from typing import Any


class MemoryRepository:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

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
            "focus_topics": json.loads(row["focus_topics"] or "[]"),
        }

    def save_learning_record(
        self,
        user_id: str,
        record_text: str,
        learned_topics: list[str],
        weaknesses: list[str],
        summary: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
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

    def save_quiz_result(self, user_id: str, question: str, answer: str, score: int, feedback: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO quiz_results(user_id, question, answer, score, feedback)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, question, answer, score, feedback),
            )
            connection.commit()

    def get_memory_snapshot(self, user_id: str) -> dict[str, Any]:
        profile = self.get_profile(user_id)
        with self._connect() as connection:
            record_rows = connection.execute(
                """
                SELECT record_text, learned_topics, weaknesses, summary, created_at
                FROM learning_records
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 3
                """,
                (user_id,),
            ).fetchall()
            weakness_rows = connection.execute(
                """
                SELECT topic, level, mastered, last_seen_at
                FROM weaknesses
                WHERE user_id = ? AND mastered = 0
                ORDER BY level DESC, last_seen_at DESC
                LIMIT 10
                """,
                (user_id,),
            ).fetchall()
        return {
            "profile": profile,
            "recent_records": [
                {
                    "record_text": row["record_text"],
                    "learned_topics": json.loads(row["learned_topics"] or "[]"),
                    "weaknesses": json.loads(row["weaknesses"] or "[]"),
                    "summary": row["summary"],
                    "created_at": row["created_at"],
                }
                for row in record_rows
            ],
            "weaknesses": [
                {
                    "topic": row["topic"],
                    "level": row["level"],
                    "mastered": bool(row["mastered"]),
                    "last_seen_at": row["last_seen_at"],
                }
                for row in weakness_rows
            ],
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
