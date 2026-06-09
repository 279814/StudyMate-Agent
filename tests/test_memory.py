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
