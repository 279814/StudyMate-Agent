import sqlite3
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.agent.graph import build_studymate_graph
from app.agent.schemas import ChatMessage, ChatRequest, ChatResponse, ToolTrace
from app.config import get_settings
from app.memory.db import init_database
from app.memory.repository import MemoryRepository
from app.rag.service import RagService

router = APIRouter(prefix="/api")
settings = get_settings()
init_database(settings.db_path)
memory_repo = MemoryRepository(settings.db_path)

DEFAULT_USER_ID = "default"
SESSION_MEMORY_LIMIT = 20


class SessionUpdate(BaseModel):
    title: str = Field(strict=True)

    @field_validator("title")
    @classmethod
    def strip_title(cls, title: str) -> str:
        title = title.strip()
        if not title:
            raise ValueError("title is required")
        return title


class ProfileUpdate(BaseModel):
    user_id: str | None = None
    goal: str = ""
    daily_time: str = ""
    focus_topics: list[str] = Field(default_factory=list)


class LearningRecordPayload(BaseModel):
    user_id: str | None = None
    record_text: str | None = None
    learned_topics: list[str] | None = None
    weaknesses: list[str] | None = None
    summary: str | None = None


class QuizResultPayload(BaseModel):
    user_id: str | None = None
    question: str | None = None
    answer: str | None = None
    score: int | None = Field(default=None, ge=0, le=100)
    feedback: str | None = None


class WeaknessPayload(BaseModel):
    user_id: str | None = None
    topic: str | None = None
    level: int | None = Field(default=None, ge=1, le=5)
    source: str | None = None
    mastered: bool | None = None


@lru_cache
def get_rag_service() -> RagService:
    return RagService.from_file(settings.knowledge_path, persist_dir=settings.chroma_path)


graph = build_studymate_graph(memory_repo=memory_repo, rag_service_factory=get_rag_service)


def _require_session(session_id: str) -> dict[str, Any]:
    session = memory_repo.get_session(session_id, DEFAULT_USER_ID)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


def _session_with_messages(session_id: str) -> dict[str, Any]:
    session = _require_session(session_id)
    return {
        "session": session,
        "messages": [ChatMessage(**message) for message in memory_repo.get_chat_messages(session_id)],
    }


def _require_record_text(payload: LearningRecordPayload) -> str:
    if payload.record_text is None:
        raise HTTPException(status_code=422, detail="record_text is required")
    return payload.record_text


def _require_question(payload: QuizResultPayload) -> str:
    if payload.question is None:
        raise HTTPException(status_code=422, detail="question is required")
    return payload.question


def _require_topic(payload: WeaknessPayload) -> str:
    if payload.topic is None:
        raise HTTPException(status_code=422, detail="topic is required")
    return payload.topic


@router.get("/sessions")
def list_sessions() -> list[dict[str, Any]]:
    return memory_repo.list_sessions(DEFAULT_USER_ID)


@router.post("/sessions")
def create_session() -> dict[str, Any]:
    return memory_repo.create_session(DEFAULT_USER_ID)


@router.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    return _session_with_messages(session_id)


@router.put("/sessions/{session_id}")
def update_session(session_id: str, payload: SessionUpdate) -> dict[str, Any]:
    _require_session(session_id)
    session = memory_repo.update_session(session_id, DEFAULT_USER_ID, payload.title)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, bool]:
    _require_session(session_id)
    deleted = memory_repo.delete_session(session_id, DEFAULT_USER_ID)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if request.session_id is None:
        session = memory_repo.create_session(DEFAULT_USER_ID)
    else:
        session = _require_session(request.session_id)

    session_id = str(session["id"])
    session_messages = memory_repo.get_chat_messages(session_id, limit=SESSION_MEMORY_LIMIT)
    state = {
        "user_id": DEFAULT_USER_ID,
        "session_id": session_id,
        "message": request.message,
        "session_messages": session_messages,
    }
    result = graph.invoke(state, config={"configurable": {"thread_id": session_id}})
    traces = [ToolTrace(**trace) for trace in result.get("traces", [])]
    answer = str(result["answer"])
    for trace in traces:
        memory_repo.save_agent_log(
            user_id=DEFAULT_USER_ID,
            intent=str(result["intent"]),
            tool_name=trace.tool_name,
            tool_input=trace.tool_input,
            tool_output=trace.tool_output,
            final_answer=answer,
        )
    memory_repo.add_chat_message(session_id, "user", request.message)
    memory_repo.add_chat_message(session_id, "assistant", answer)
    messages = [ChatMessage(**message) for message in memory_repo.get_chat_messages(session_id)]
    return ChatResponse(
        user_id=DEFAULT_USER_ID,
        session_id=session_id,
        intent=result["intent"],
        answer=answer,
        memory_updated=result.get("memory_updated", False),
        traces=traces,
        messages=messages,
    )


@router.get("/memory")
def memory() -> dict[str, Any]:
    return memory_repo.get_memory_snapshot(DEFAULT_USER_ID)


@router.get("/memory/profile")
def get_profile() -> dict[str, Any]:
    return memory_repo.get_profile(DEFAULT_USER_ID)


@router.put("/memory/profile")
def update_profile(payload: ProfileUpdate) -> dict[str, Any]:
    memory_repo.save_goal(
        DEFAULT_USER_ID,
        payload.goal,
        payload.daily_time,
        payload.focus_topics,
    )
    return memory_repo.get_profile(DEFAULT_USER_ID)


@router.get("/memory/records")
def list_learning_records() -> list[dict[str, Any]]:
    return memory_repo.list_learning_records(DEFAULT_USER_ID)


@router.post("/memory/records")
def create_learning_record(payload: LearningRecordPayload) -> dict[str, Any]:
    record_id = memory_repo.save_learning_record(
        DEFAULT_USER_ID,
        _require_record_text(payload),
        payload.learned_topics or [],
        payload.weaknesses or [],
        payload.summary or "",
    )
    record = memory_repo.update_learning_record(record_id, DEFAULT_USER_ID)
    if record is None:
        raise HTTPException(status_code=404, detail="Learning record not found")
    return record


@router.put("/memory/records/{record_id}")
def update_learning_record(record_id: int, payload: LearningRecordPayload) -> dict[str, Any]:
    record = memory_repo.update_learning_record(
        record_id,
        DEFAULT_USER_ID,
        record_text=payload.record_text,
        learned_topics=payload.learned_topics,
        weaknesses=payload.weaknesses,
        summary=payload.summary,
    )
    if record is None:
        raise HTTPException(status_code=404, detail="Learning record not found")
    return record


@router.delete("/memory/records/{record_id}")
def delete_learning_record(record_id: int) -> dict[str, bool]:
    if not memory_repo.delete_learning_record(record_id, DEFAULT_USER_ID):
        raise HTTPException(status_code=404, detail="Learning record not found")
    return {"deleted": True}


@router.get("/memory/quizzes")
def list_quiz_results() -> list[dict[str, Any]]:
    return memory_repo.list_quiz_results(DEFAULT_USER_ID)


@router.post("/memory/quizzes")
def create_quiz_result(payload: QuizResultPayload) -> dict[str, Any]:
    quiz_id = memory_repo.save_quiz_result(
        DEFAULT_USER_ID,
        _require_question(payload),
        payload.answer or "",
        payload.score if payload.score is not None else 0,
        payload.feedback or "",
    )
    quiz = memory_repo.update_quiz_result(quiz_id, DEFAULT_USER_ID)
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz result not found")
    return quiz


@router.put("/memory/quizzes/{quiz_id}")
def update_quiz_result(quiz_id: int, payload: QuizResultPayload) -> dict[str, Any]:
    quiz = memory_repo.update_quiz_result(
        quiz_id,
        DEFAULT_USER_ID,
        question=payload.question,
        answer=payload.answer,
        score=payload.score,
        feedback=payload.feedback,
    )
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz result not found")
    return quiz


@router.delete("/memory/quizzes/{quiz_id}")
def delete_quiz_result(quiz_id: int) -> dict[str, bool]:
    if not memory_repo.delete_quiz_result(quiz_id, DEFAULT_USER_ID):
        raise HTTPException(status_code=404, detail="Quiz result not found")
    return {"deleted": True}


@router.get("/memory/weaknesses")
def list_weaknesses() -> list[dict[str, Any]]:
    return memory_repo.list_weaknesses(DEFAULT_USER_ID)


@router.post("/memory/weaknesses")
def create_weakness(payload: WeaknessPayload) -> dict[str, Any]:
    return memory_repo.save_weakness(
        DEFAULT_USER_ID,
        _require_topic(payload),
        level=payload.level if payload.level is not None else 1,
        source=payload.source or "manual",
        mastered=payload.mastered if payload.mastered is not None else False,
    )


@router.put("/memory/weaknesses/{weakness_id}")
def update_weakness(weakness_id: int, payload: WeaknessPayload) -> dict[str, Any]:
    try:
        weakness = memory_repo.update_weakness(
            weakness_id,
            DEFAULT_USER_ID,
            topic=payload.topic,
            level=payload.level,
            source=payload.source,
            mastered=payload.mastered,
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Weakness topic already exists") from exc
    if weakness is None:
        raise HTTPException(status_code=404, detail="Weakness not found")
    return weakness


@router.delete("/memory/weaknesses/{weakness_id}")
def delete_weakness(weakness_id: int) -> dict[str, bool]:
    if not memory_repo.delete_weakness(weakness_id, DEFAULT_USER_ID):
        raise HTTPException(status_code=404, detail="Weakness not found")
    return {"deleted": True}


@router.get("/logs")
def logs() -> list[dict[str, Any]]:
    return memory_repo.get_agent_logs(DEFAULT_USER_ID)
