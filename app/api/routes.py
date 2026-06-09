from functools import lru_cache

from fastapi import APIRouter

from app.agent.graph import build_studymate_graph
from app.agent.schemas import ChatRequest, ChatResponse, ToolTrace
from app.config import get_settings
from app.memory.db import init_database
from app.memory.repository import MemoryRepository
from app.rag.service import RagService

router = APIRouter(prefix="/api")
settings = get_settings()
init_database(settings.db_path)
memory_repo = MemoryRepository(settings.db_path)
graph = build_studymate_graph()


@lru_cache
def get_rag_service() -> RagService:
    return RagService.from_file(settings.knowledge_path, persist_dir=settings.chroma_path)


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    state = {
        "user_id": request.user_id,
        "message": request.message,
        "memory_repo": memory_repo,
    }
    # 只有知识学习问题需要真实 RAG。其他节点依然会调用真实模型，但不提前构建向量库。
    if not any(keyword in request.message for keyword in ["计划", "准备", "今天学", "学了", "出题", "自测", "评分", "我的答案"]):
        state["rag_service"] = get_rag_service()

    result = graph.invoke(state, config={"configurable": {"thread_id": request.user_id}})
    traces = [ToolTrace(**trace) for trace in result.get("traces", [])]
    for trace in traces:
        memory_repo.save_agent_log(
            user_id=request.user_id,
            intent=str(result["intent"]),
            tool_name=trace.tool_name,
            tool_input=trace.tool_input,
            tool_output=trace.tool_output,
            final_answer=result["answer"],
        )
    return ChatResponse(
        user_id=request.user_id,
        intent=result["intent"],
        answer=result["answer"],
        memory_updated=result.get("memory_updated", False),
        traces=traces,
    )


@router.get("/memory")
def memory(user_id: str = "default") -> dict:
    return memory_repo.get_memory_snapshot(user_id)


@router.get("/logs")
def logs(user_id: str = "default") -> list[dict]:
    return memory_repo.get_agent_logs(user_id)
