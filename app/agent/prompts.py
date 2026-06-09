from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """
你是 StudyMate Agent，一个面向大学生技术学习和面试备考的个性化学习复盘智能体。
你必须基于用户目标、知识库检索结果和历史记忆回答，不要编造。
如果知识库中没有明确依据，必须明确说明“知识库中没有找到明确依据”。
输出要清晰、可执行，优先使用列表、表格或结构化 JSON。
""".strip()


def build_learn_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "用户问题：{message}\n\n用户记忆：{memory}\n\n知识库内容：{context}"),
        ]
    )


def build_plan_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "用户目标：{message}\n请生成阶段化学习计划，输出结构化 JSON。"),
        ]
    )


def build_review_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "请根据学习记录做复盘。\n学习记录：{message}\n初步识别：{signals}"),
        ]
    )


def build_quiz_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "请根据以下薄弱点生成自测题。\n薄弱点：{weaknesses}"),
        ]
    )


def build_grade_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "请根据题目、参考要点和用户答案评分。\n题目：{question}\n参考要点：{expected_points}\n用户答案：{answer}"),
        ]
    )
