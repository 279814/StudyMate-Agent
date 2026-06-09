import re

from app.agent.schemas import ReviewResult

KNOWN_TOPICS = [
    "RAG",
    "chunk",
    "Top-K",
    "rerank",
    "MRR",
    "NDCG",
    "RRF",
    "Agent",
    "Agent Runtime",
    "Function Calling",
    "Memory",
    "上下文",
]


def extract_learning_signals(record: str) -> ReviewResult:
    learned = [topic for topic in KNOWN_TOPICS if topic.lower() in record.lower()]
    weaknesses: list[str] = []
    for pattern in [r"([A-Za-z0-9\-一-鿿 ]+?)还不太懂", r"([A-Za-z0-9\-一-鿿 ]+?)不懂"]:
        for match in re.findall(pattern, record):
            cleaned = match.strip(" ，,。")
            for topic in KNOWN_TOPICS:
                if topic.lower() in cleaned.lower() and topic not in weaknesses:
                    weaknesses.append(topic)
    summary = "你今天主要学习了" + "、".join(learned or ["若干知识点"]) + "。"
    if weaknesses:
        summary += "仍需重点复习：" + "、".join(weaknesses) + "。"
    next_actions = [f"复习 {topic} 的定义、作用和面试回答框架" for topic in weaknesses] or [
        "把今天的知识点整理成面试回答模板"
    ]
    return ReviewResult(learned=learned or ["未识别到明确知识点"], weaknesses=weaknesses, summary=summary, next_actions=next_actions)
