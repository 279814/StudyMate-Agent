import sqlite3
from pathlib import Path

from app.memory.db import init_database
from app.memory.repository import MemoryRepository


def test_save_goal_and_read_profile(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    repo.save_goal("u1", "14 天准备 AI 应用开发面试", "2 小时", ["RAG", "Agent"])
    profile = repo.get_profile("u1")

    assert profile["goal"] == "14 天准备 AI 应用开发面试"
    assert profile["daily_time"] == "2 小时"
    assert "RAG" in profile["focus_topics"]


def test_save_learning_record_updates_weaknesses(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    repo.save_learning_record(
        user_id="u1",
        record_text="我今天学了 RAG，但 MRR 不懂",
        learned_topics=["RAG"],
        weaknesses=["MRR"],
        summary="RAG 基础已学习，MRR 仍需复习。",
    )

    memory = repo.get_memory_snapshot("u1")
    assert memory["recent_records"][0]["summary"] == "RAG 基础已学习，MRR 仍需复习。"
    assert memory["weaknesses"][0]["topic"] == "MRR"


def test_update_learning_record_syncs_weaknesses(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    record_id = repo.save_learning_record(
        user_id="u1",
        record_text="RAG 评估复盘",
        learned_topics=["RAG"],
        weaknesses=["MRR", "AUC"],
        summary="MRR 和 AUC 需要复习。",
    )
    repo.save_learning_record(
        user_id="u1",
        record_text="排序评估复盘",
        learned_topics=["Ranking"],
        weaknesses=["MRR"],
        summary="MRR 仍需要复习。",
    )

    updated = repo.update_learning_record(
        record_id,
        "u1",
        weaknesses=["NDCG"],
        summary="NDCG 需要复习。",
    )

    active_topics = {weakness["topic"] for weakness in repo.list_weaknesses("u1", active_only=True)}
    all_weaknesses = {weakness["topic"]: weakness for weakness in repo.list_weaknesses("u1")}
    snapshot_topics = {weakness["topic"] for weakness in repo.get_memory_snapshot("u1")["weaknesses"]}

    assert updated is not None
    assert updated["weaknesses"] == ["NDCG"]
    assert active_topics == {"MRR", "NDCG"}
    assert snapshot_topics == {"MRR", "NDCG"}
    assert all_weaknesses["AUC"]["mastered"] is True


def test_update_learning_record_keeps_existing_weakness_level(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    record_id = repo.save_learning_record(
        user_id="u1",
        record_text="RAG 评估复盘",
        learned_topics=["RAG"],
        weaknesses=["MRR"],
        summary="MRR 需要复习。",
    )
    before = {weakness["topic"]: weakness for weakness in repo.list_weaknesses("u1")}

    repo.update_learning_record(record_id, "u1", weaknesses=["MRR"], summary="MRR 仍需要复习。")

    after = {weakness["topic"]: weakness for weakness in repo.list_weaknesses("u1")}
    assert after["MRR"]["level"] == before["MRR"]["level"]
    assert after["MRR"]["mastered"] is False


def test_delete_learning_record_clears_unique_active_weakness(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    deleted_id = repo.save_learning_record(
        user_id="u1",
        record_text="RAG 评估复盘",
        learned_topics=["RAG"],
        weaknesses=["MRR", "AUC"],
        summary="MRR 和 AUC 需要复习。",
    )
    repo.save_learning_record(
        user_id="u1",
        record_text="排序评估复盘",
        learned_topics=["Ranking"],
        weaknesses=["MRR"],
        summary="MRR 仍需要复习。",
    )

    deleted = repo.delete_learning_record(deleted_id, "u1")

    active_topics = {weakness["topic"] for weakness in repo.list_weaknesses("u1", active_only=True)}
    snapshot_topics = {weakness["topic"] for weakness in repo.get_memory_snapshot("u1")["weaknesses"]}
    all_weaknesses = {weakness["topic"]: weakness for weakness in repo.list_weaknesses("u1")}

    assert deleted is True
    assert repo.delete_learning_record(deleted_id, "u1") is False
    assert active_topics == {"MRR"}
    assert snapshot_topics == {"MRR"}
    assert all_weaknesses["AUC"]["mastered"] is True
    assert [record["id"] for record in repo.list_learning_records("u1")] != [deleted_id]


def test_quiz_result_update_and_delete(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    quiz_id = repo.save_quiz_result("u1", "什么是 MRR？", "不知道", 1, "需要复习")

    updated = repo.update_quiz_result(
        quiz_id,
        "u1",
        answer="平均倒数排名",
        score=5,
        feedback="回答正确",
    )

    assert updated is not None
    assert updated["question"] == "什么是 MRR？"
    assert updated["answer"] == "平均倒数排名"
    assert updated["score"] == 5
    assert repo.list_quiz_results("u1")[0]["feedback"] == "回答正确"
    assert repo.delete_quiz_result(quiz_id, "u1") is True
    assert repo.delete_quiz_result(quiz_id, "u1") is False
    assert repo.list_quiz_results("u1") == []


def test_weakness_save_update_and_delete(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    weakness = repo.save_weakness("u1", "MRR", level=2, source="manual", mastered=False)

    updated = repo.update_weakness(
        weakness["id"],
        "u1",
        topic="NDCG",
        level=4,
        source="review",
        mastered=True,
    )

    assert updated is not None
    assert updated["topic"] == "NDCG"
    assert updated["level"] == 4
    assert updated["source"] == "review"
    assert updated["mastered"] is True
    assert repo.list_weaknesses("u1", active_only=True) == []
    assert repo.delete_weakness(weakness["id"], "u1") is True
    assert repo.delete_weakness(weakness["id"], "u1") is False
    assert repo.list_weaknesses("u1") == []


def test_save_agent_log(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    repo.save_agent_log(
        user_id="u1",
        intent="review_record",
        tool_name="review_tool",
        tool_input={"record": "abc"},
        tool_output={"weaknesses": ["MRR"]},
        final_answer="已完成复盘",
    )

    logs = repo.get_agent_logs("u1")
    assert logs[0]["intent"] == "review_record"
    assert logs[0]["tool_name"] == "review_tool"


def test_create_session_and_append_messages(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    session = repo.create_session("u1", title="2026-06-10 10:00:00")
    repo.add_chat_message(session["id"], "user", "请帮我复习 RAG")
    repo.add_chat_message(session["id"], "assistant", "我们先从检索开始。")

    saved_session = repo.get_session(session["id"], "u1")
    messages = repo.get_chat_messages(session["id"])

    assert saved_session is not None
    assert saved_session["title"] == "2026-06-10 10:00:00"
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert [message["content"] for message in messages] == ["请帮我复习 RAG", "我们先从检索开始。"]


def test_list_sessions_orders_by_created_at_desc(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    older = repo.create_session("u1", title="older")
    newer = repo.create_session("u1", title="newer")
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE chat_sessions SET created_at = ? WHERE id = ?",
            ("2026-06-10 09:00:00", older["id"]),
        )
        connection.execute(
            "UPDATE chat_sessions SET created_at = ? WHERE id = ?",
            ("2026-06-10 10:00:00", newer["id"]),
        )
        connection.commit()

    sessions = repo.list_sessions("u1")

    assert [session["id"] for session in sessions] == [newer["id"], older["id"]]


def test_update_session_changes_title_for_owner_only(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    session = repo.create_session("u1", title="old")

    updated = repo.update_session(session["id"], "u1", "new")

    assert updated is not None
    assert updated["id"] == session["id"]
    assert updated["user_id"] == "u1"
    assert updated["title"] == "new"
    assert repo.get_session(session["id"], "u1")["title"] == "new"
    assert repo.update_session(session["id"], "u2", "other") is None


def test_list_sessions_orders_same_second_by_insertion_desc(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    first = repo.create_session("u1", title="first")
    second = repo.create_session("u1", title="second")
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE chat_sessions SET id = ?, created_at = ? WHERE id = ?",
            ("z-first", "2026-06-10 10:00:00", first["id"]),
        )
        connection.execute(
            "UPDATE chat_sessions SET id = ?, created_at = ? WHERE id = ?",
            ("a-second", "2026-06-10 10:00:00", second["id"]),
        )
        connection.commit()

    sessions = repo.list_sessions("u1")

    assert [session["id"] for session in sessions] == ["a-second", "z-first"]


def test_delete_session_removes_messages(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    session = repo.create_session("u1")
    repo.add_chat_message(session["id"], "user", "你好")

    deleted = repo.delete_session(session["id"], "u1")

    assert deleted is True
    assert repo.get_session(session["id"], "u1") is None
    assert repo.get_chat_messages(session["id"]) == []


def test_memory_snapshot_includes_quizzes_and_excludes_logs(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    repo.save_goal("u1", "准备 AI 面试", "1 小时", ["RAG"])
    repo.save_learning_record(
        user_id="u1",
        record_text="学习了 RAG 评估",
        learned_topics=["RAG"],
        weaknesses=["MRR"],
        summary="需要继续复习 MRR。",
    )
    repo.save_quiz_result("u1", "什么是 MRR？", "平均倒数排名", 4, "回答基本正确")
    repo.save_agent_log(
        user_id="u1",
        intent="generate_quiz",
        tool_name="quiz_tool",
        tool_input={"topic": "RAG"},
        tool_output={"question": "什么是 MRR？"},
        final_answer="已生成测验",
    )

    snapshot = repo.get_memory_snapshot("u1")

    assert set(snapshot) == {"profile", "learning_records", "recent_records", "weaknesses", "quiz_results"}
    assert snapshot["profile"]["goal"] == "准备 AI 面试"
    assert snapshot["learning_records"][0]["summary"] == "需要继续复习 MRR。"
    assert snapshot["quiz_results"][0]["question"] == "什么是 MRR？"
    assert snapshot["weaknesses"][0]["topic"] == "MRR"
    assert "agent_logs" not in snapshot
