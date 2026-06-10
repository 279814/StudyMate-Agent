from typing import Any

from app.memory.repository import MemoryRepository


def build_memory_context(
    repo: MemoryRepository,
    user_id: str,
    session_messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    snapshot = repo.get_memory_snapshot(user_id)
    learning_records = snapshot.get("learning_records") or snapshot.get("recent_records", [])
    return {
        "long_term_memory": {
            "profile": snapshot.get("profile", {}),
            "learning_records": learning_records,
            "quiz_results": snapshot.get("quiz_results", []),
            "weaknesses": snapshot.get("weaknesses", []),
        },
        "session_messages": session_messages or [],
    }


def format_memory_context(memory_context: dict[str, Any]) -> str:
    long_term = memory_context.get("long_term_memory", {}) or {}
    profile = long_term.get("profile", {}) or {}
    records = (long_term.get("learning_records", []) or [])[:10]
    quizzes = (long_term.get("quiz_results", []) or [])[:10]
    weaknesses = (long_term.get("weaknesses", []) or [])[:10]
    session_messages = (memory_context.get("session_messages", []) or [])[-20:]

    sections = ["长期记忆"]

    profile_lines = ["用户简介："]
    if profile:
        goal = profile.get("goal") or "未设置"
        daily_time = profile.get("daily_time") or "未设置"
        focus_topics = profile.get("focus_topics") or []
        profile_lines.extend(
            [
                f"- 目标：{goal}",
                f"- 每日学习时间：{daily_time}",
                f"- 关注主题：{', '.join(map(str, focus_topics)) if focus_topics else '未设置'}",
            ]
        )
    else:
        profile_lines.append("- 暂无用户简介。")
    sections.append("\n".join(profile_lines))

    record_lines = ["学习记录："]
    if records:
        for index, record in enumerate(records, start=1):
            learned_topics = record.get("learned_topics") or []
            record_weaknesses = record.get("weaknesses") or []
            record_lines.append(
                f"{index}. summary：{record.get('summary') or '无'}；"
                f"已学：{', '.join(map(str, learned_topics)) if learned_topics else '无'}；"
                f"薄弱：{', '.join(map(str, record_weaknesses)) if record_weaknesses else '无'}；"
                f"记录：{record.get('record_text') or '无'}"
            )
    else:
        record_lines.append("- 暂无学习记录。")
    sections.append("\n".join(record_lines))

    quiz_lines = ["测验结果："]
    if quizzes:
        for index, quiz in enumerate(quizzes, start=1):
            quiz_lines.append(
                f"{index}. 题目：{quiz.get('question') or '无'}；"
                f"得分：{quiz.get('score', '无')}；"
                f"反馈：{quiz.get('feedback') or '无'}"
            )
    else:
        quiz_lines.append("- 暂无测验结果。")
    sections.append("\n".join(quiz_lines))

    weakness_lines = ["薄弱点："]
    if weaknesses:
        for index, weakness in enumerate(weaknesses, start=1):
            if isinstance(weakness, dict):
                weakness_lines.append(
                    f"{index}. {weakness.get('topic') or '未知'}"
                    f"（level={weakness.get('level', '未知')}，mastered={weakness.get('mastered', False)}）"
                )
            else:
                weakness_lines.append(f"{index}. {weakness}")
    else:
        weakness_lines.append("- 暂无薄弱点。")
    sections.append("\n".join(weakness_lines))

    session_lines = ["当前会话记忆："]
    if session_messages:
        for index, message in enumerate(session_messages, start=1):
            role = message.get("role", "unknown") if isinstance(message, dict) else "unknown"
            content = message.get("content", message) if isinstance(message, dict) else message
            session_lines.append(f"{index}. {role}: {content}")
    else:
        session_lines.append("- 暂无当前会话消息。")
    sections.append("\n".join(session_lines))

    return "\n\n".join(sections)


def format_rag_context(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "本轮 RAG 检索结果：\n知识库中没有找到明确依据。"

    lines = ["本轮 RAG 检索结果："]
    for index, chunk in enumerate(chunks, start=1):
        lines.append(
            f"{index}. section={chunk.get('section', '未分类')}；"
            f"source={chunk.get('source', 'unknown')}；"
            f"score={chunk.get('score', '未知')}\n"
            f"content={chunk.get('content', '')}"
        )
    return "\n".join(lines)
