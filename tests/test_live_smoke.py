import pytest

from app.agent.graph import build_studymate_graph
from app.config import get_settings
from app.memory.db import init_database
from app.memory.repository import MemoryRepository


@pytest.mark.integration
def test_real_model_end_to_end(tmp_path):
    settings = get_settings()
    if not settings.llm_api_key or not settings.llm_base_url:
        pytest.skip("Real LLM credentials are required for this smoke test")

    db_path = tmp_path / "test.db"
    init_database(db_path)
    memory_repo = MemoryRepository(db_path)
    app = build_studymate_graph()
    result = app.invoke(
        {"user_id": "default", "message": "我今天学了 RAG，但 MRR 还不太懂", "memory_repo": memory_repo},
        config={"configurable": {"thread_id": "default"}},
    )

    assert result["intent"] == "review_record"
    assert "MRR" in result["answer"]
