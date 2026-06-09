from app.agent.schemas import IntentType


def detect_intent(message: str) -> IntentType:
    text = message.strip().lower()

    if any(keyword in text for keyword in ["评分", "打分", "我的答案", "评价我的回答"]):
        return IntentType.GRADE_ANSWER
    if any(keyword in text for keyword in ["出题", "自测", "测验", "题目", "根据我的薄弱点"]):
        return IntentType.GENERATE_QUIZ
    if any(keyword in text for keyword in ["今天学", "学了", "复盘", "总结", "薄弱", "不太懂", "不懂"]):
        return IntentType.REVIEW_RECORD
    if any(keyword in text for keyword in ["计划", "准备", "天", "每天", "学习路线", "安排"]):
        return IntentType.MAKE_PLAN
    return IntentType.LEARN_TOPIC
