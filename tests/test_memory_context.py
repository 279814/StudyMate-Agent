from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agent.graph import _build_retrieve_node, _build_route_node
from app.agent.prompts import build_grade_prompt, build_learn_prompt, build_plan_prompt, build_quiz_prompt, build_review_prompt
from app.agent.schemas import QuizSet
from app.memory.db import init_database
from app.memory.repository import MemoryRepository
from app.tools.memory import build_memory_context, format_memory_context, format_rag_context


def test_format_memory_context_contains_long_term_and_session_memory(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)

    repo.save_goal("u1", "准备 AI 面试", "1 小时", ["RAG", "Agent"])
    repo.save_learning_record(
        user_id="u1",
        record_text="我今天学了 RAG，但 MRR 不懂",
        learned_topics=["RAG"],
        weaknesses=["MRR"],
        summary="summary: RAG 基础已学习，MRR 仍需复习。",
    )
    repo.save_quiz_result(
        user_id="u1",
        question="什么是 MRR？",
        answer="平均倒数排名",
        score=75,
        feedback="需要补充计算方式。",
    )
    repo.save_agent_log(
        user_id="u1",
        intent="learn_topic",
        tool_name="debug_tool",
        tool_input={"debug": True},
        tool_output={"answer": "debug answer"},
        final_answer="debug answer",
    )

    memory_context = build_memory_context(
        repo,
        "u1",
        session_messages=[{"role": "user", "content": "上一轮问题：MRR 怎么计算？"}],
    )
    formatted = format_memory_context(memory_context)

    assert "用户简介" in formatted
    assert "准备 AI 面试" in formatted
    assert "学习记录" in formatted
    assert "summary" in formatted
    assert "测验结果" in formatted
    assert "75" in formatted
    assert "薄弱点" in formatted
    assert "MRR" in formatted
    assert "当前会话记忆" in formatted
    assert "上一轮问题" in formatted
    assert "debug answer" not in formatted
    assert "agent_logs" not in formatted
    assert memory_context["long_term_memory"]["learning_records"]
    assert memory_context["long_term_memory"]["quiz_results"]


def test_format_rag_context_only_uses_current_chunks():
    chunks = [
        {
            "section": "检索评估",
            "source": "ai_interview.md",
            "score": 0.87,
            "content": "MRR 衡量第一个相关结果的倒数排名。",
        }
    ]

    formatted = format_rag_context(chunks)

    assert "本轮 RAG 检索结果" in formatted
    assert "检索评估" in formatted
    assert "ai_interview.md" in formatted
    assert "0.87" in formatted
    assert "MRR 衡量第一个相关结果的倒数排名。" in formatted
    assert "历史检索" not in formatted


def test_format_rag_context_handles_empty_result():
    assert format_rag_context([]) == "本轮 RAG 检索结果：\n知识库中没有找到明确依据。"


def test_route_node_resets_per_turn_memory_fields():
    route_node = _build_route_node()

    result = route_node(
        {
            "user_id": "u1",
            "message": "请讲讲 RAG",
            "memory_updated": True,
            "retrieved_chunks": [{"section": "old", "content": "old"}],
            "memory_context": {"old": True},
            "prompt_context": "old prompt",
            "rag_context": "old rag",
        }
    )

    assert result["memory_updated"] is False
    assert result["retrieved_chunks"] == []
    assert result["memory_context"] == {}
    assert result["prompt_context"] == ""
    assert result["rag_context"] == format_rag_context([])


def test_quiz_set_rejects_empty_questions():
    with pytest.raises(ValidationError):
        QuizSet(questions=[])


class FakeRagService:
    def search(self, query: str, top_k: int):
        assert query == "MRR 怎么计算？"
        assert top_k == 5
        return [
            {
                "section": "检索评估",
                "source": "ai_interview.md",
                "score": 0.9,
                "content": "MRR 是平均倒数排名。",
            }
        ]


def test_retrieve_node_builds_current_memory_and_rag_prompt_context(tmp_path: Path):
    db_path = tmp_path / "test.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)
    repo.save_goal("u1", "准备 AI 面试", "1 小时", ["RAG"])
    repo.save_learning_record("u1", "MRR 不懂", ["RAG"], ["MRR"], "summary: 需要复习 MRR")

    retrieve_node = _build_retrieve_node(repo, lambda: FakeRagService())
    result = retrieve_node(
        {
            "user_id": "u1",
            "message": "MRR 怎么计算？",
            "session_messages": [{"role": "user", "content": "上一轮问题"}],
        }
    )

    assert result["retrieved_chunks"][0]["content"] == "MRR 是平均倒数排名。"
    assert result["memory_context"]["long_term_memory"]["profile"]["goal"] == "准备 AI 面试"
    assert "当前会话记忆" in result["prompt_context"]
    assert "上一轮问题" in result["prompt_context"]
    assert "本轮 RAG 检索结果" in result["rag_context"]
    assert "MRR 是平均倒数排名。" in result["rag_context"]
    assert result["traces"][0]["tool_name"] == "rag_retriever"


def test_all_prompts_require_prompt_context_and_rag_context():
    prompts = [
        build_learn_prompt(),
        build_plan_prompt(),
        build_review_prompt(),
        build_quiz_prompt(),
        build_grade_prompt(),
    ]

    for prompt in prompts:
        assert "prompt_context" in prompt.input_variables
        assert "rag_context" in prompt.input_variables
