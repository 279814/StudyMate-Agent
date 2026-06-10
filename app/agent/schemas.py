from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class IntentType(StrEnum):
    MAKE_PLAN = "make_plan"
    LEARN_TOPIC = "learn_topic"
    REVIEW_RECORD = "review_record"
    GENERATE_QUIZ = "generate_quiz"
    GRADE_ANSWER = "grade_answer"


class ChatMessage(BaseModel):
    id: int | None = None
    session_id: str | None = None
    role: str
    content: str
    created_at: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    user_id: str | None = None


class ToolTrace(BaseModel):
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: dict[str, Any]


class ChatResponse(BaseModel):
    user_id: str
    session_id: str
    intent: IntentType
    answer: str
    memory_updated: bool = False
    traces: list[ToolTrace] = Field(default_factory=list)
    messages: list[ChatMessage] = Field(default_factory=list)


class StudyPlanStage(BaseModel):
    name: str
    days: str
    tasks: list[str]


class StudyPlan(BaseModel):
    goal: str
    daily_time: str = "未指定"
    focus_topics: list[str] = Field(default_factory=list)
    stages: list[StudyPlanStage]


class ReviewResult(BaseModel):
    learned: list[str]
    weaknesses: list[str]
    summary: str
    next_actions: list[str]


class QuizQuestion(BaseModel):
    id: int
    question: str
    expected_points: list[str]


class QuizSet(BaseModel):
    questions: list[QuizQuestion] = Field(min_length=1)


class GradeResult(BaseModel):
    score: int = Field(ge=0, le=100)
    strengths: list[str]
    problems: list[str]
    suggestion: str
    keep_as_weakness: bool = True
