from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from app.agent.schemas import IntentType


class StudyMateState(TypedDict, total=False):
    user_id: str
    session_id: str
    message: str
    session_messages: list[dict[str, Any]]
    intent: IntentType
    answer: str
    memory_updated: bool
    retrieved_chunks: list[dict[str, Any]]
    memory_context: dict[str, Any]
    prompt_context: str
    rag_context: str
    traces: list[dict[str, Any]]
    profile: dict[str, Any]
    weaknesses: list[str]
    messages: Annotated[list[BaseMessage], add_messages]
