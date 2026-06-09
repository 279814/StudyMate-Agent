from app.agent.schemas import GradeResult, QuizQuestion

QUESTION_BANK = {
    "MRR": "MRR 主要用来评估什么？",
    "NDCG": "NDCG 适合评估什么类型的排序效果？",
    "RRF": "RRF 为什么适合融合不同检索结果？",
    "Function Calling": "Function Calling 中为什么后端不能完全相信模型参数？",
    "Memory": "Agent 的短期记忆和长期记忆有什么区别？",
    "Agent Runtime": "Agent Runtime 通常包含哪些核心模块？",
}

EXPECTED_POINTS = {
    "MRR": ["第一个正确结果", "排序位置", "检索评估"],
    "NDCG": ["排序质量", "相关性等级", "位置折损"],
    "RRF": ["按排名融合", "避免分数体系不一致", "多路召回"],
    "Function Calling": ["参数校验", "权限校验", "后端执行"],
    "Memory": ["短期服务当前任务", "长期保存稳定偏好", "按需检索"],
    "Agent Runtime": ["状态管理", "工具调用", "循环控制", "异常处理", "日志"],
}


def default_expected_points(topic: str) -> list[str]:
    return EXPECTED_POINTS.get(topic, ["定义", "作用", "项目应用"])


def generate_quiz(weaknesses: list[str], count: int = 5) -> list[QuizQuestion]:
    topics = weaknesses or ["MRR", "RRF", "Function Calling", "Memory", "Agent Runtime"]
    questions: list[QuizQuestion] = []
    for index, topic in enumerate(topics[:count], start=1):
        questions.append(
            QuizQuestion(
                id=index,
                question=QUESTION_BANK.get(topic, f"请解释 {topic} 的核心概念和应用场景。"),
                expected_points=default_expected_points(topic),
            )
        )
    return questions


def grade_answer(answer: str, expected_points: list[str]) -> GradeResult:
    matched = [point for point in expected_points if point.lower() in answer.lower()]
    score = min(100, 40 + len(matched) * 20)
    missing = [point for point in expected_points if point not in matched]
    return GradeResult(
        score=score,
        strengths=[f"提到了关键点：{item}" for item in matched] or ["能够尝试回答问题"],
        problems=[f"缺少关键点：{item}" for item in missing] or ["主要要点已经覆盖"],
        suggestion="建议按照 定义 → 作用 → 项目应用 → 工程注意点 的结构补充回答。",
        keep_as_weakness=score < 80,
    )
