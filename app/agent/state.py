from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from app.agent.schemas import IntentType


class StudyMateState(TypedDict, total=False):
    user_id: str
    message: str
    intent: IntentType
    answer: str
    memory_updated: bool
    retrieved_chunks: list[dict[str, Any]]
    traces: list[dict[str, Any]]
    profile: dict[str, Any]
    weaknesses: list[str]
    memory_repo: Any
    rag_service: Any
    messages: Annotated[list[BaseMessage], add_messages]
