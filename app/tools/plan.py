import re

from app.agent.schemas import StudyPlan, StudyPlanStage

DEFAULT_TOPICS = ["RAG", "Agent", "Function Calling", "Memory"]


def default_focus_topics(message: str) -> list[str]:
    text = message.lower()
    topics = [topic for topic in DEFAULT_TOPICS if topic.lower() in text]
    return topics or DEFAULT_TOPICS


def build_local_plan(message: str) -> StudyPlan:
    days_match = re.search(r"(\d+)\s*天", message)
    daily_match = re.search(r"每天\s*(\d+)\s*小?时", message)
    total_days = int(days_match.group(1)) if days_match else 14
    daily_time = f"{daily_match.group(1)} 小时" if daily_match else "未指定"
    topics = default_focus_topics(message)
    stages = [
        StudyPlanStage(
            name="RAG 基础",
            days=f"1-{max(2, total_days // 4)}",
            tasks=["理解检索增强生成流程", "学习 chunk 切分", "学习 Top-K 召回"],
        ),
        StudyPlanStage(
            name="Agent 与工具调用",
            days=f"{max(3, total_days // 4 + 1)}-{max(5, total_days // 2)}",
            tasks=["理解 LangGraph 节点编排", "学习工具调用", "学习结构化输出"],
        ),
        StudyPlanStage(
            name="Memory 与复盘",
            days=f"{max(6, total_days // 2 + 1)}-{max(8, total_days - 3)}",
            tasks=["区分短期与长期记忆", "复盘薄弱点", "调整下一轮计划"],
        ),
        StudyPlanStage(
            name="模拟面试",
            days=f"{max(9, total_days - 2)}-{total_days}",
            tasks=["生成自测题", "评分答案", "整理项目讲法"],
        ),
    ]
    return StudyPlan(goal="准备 AI 应用开发实习面试", daily_time=daily_time, focus_topics=topics, stages=stages)
