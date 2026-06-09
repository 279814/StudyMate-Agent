from app.agent.router import detect_intent
from app.agent.schemas import IntentType


def test_detect_make_plan():
    assert detect_intent("我想 14 天准备 AI 应用开发面试，每天 2 小时") == IntentType.MAKE_PLAN


def test_detect_review_record():
    assert detect_intent("我今天学了 RAG 流程，但 MRR 还不太懂") == IntentType.REVIEW_RECORD


def test_detect_generate_quiz():
    assert detect_intent("根据我的薄弱点给我出 5 道自测题") == IntentType.GENERATE_QUIZ


def test_detect_grade_answer():
    assert detect_intent("这是我的答案，请帮我评分") == IntentType.GRADE_ANSWER


def test_detect_learn_topic_as_default():
    assert detect_intent("Agent Runtime 是怎么设计的") == IntentType.LEARN_TOPIC
