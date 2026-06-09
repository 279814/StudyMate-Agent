from pathlib import Path

import pytest

from app.rag.loader import load_markdown
from app.rag.service import RagService
from app.rag.splitter import split_markdown


def test_load_markdown(tmp_path: Path):
    path = tmp_path / "note.md"
    path.write_text("# Agent\nAgent Runtime 是任务执行引擎。", encoding="utf-8")
    assert "Agent Runtime" in load_markdown(path)


def test_split_markdown_keeps_heading_metadata():
    text = "# RAG\nRAG 流程包括检索和生成。\n\n# Agent\nAgent Runtime 负责工具调用。"
    docs = split_markdown(text, source="note.md")

    assert len(docs) >= 2
    assert docs[0].metadata["section"] == "RAG"
    assert docs[1].metadata["section"] == "Agent"


@pytest.mark.integration
def test_rag_service_returns_relevant_chunk_with_real_embedding(tmp_path: Path):
    knowledge = tmp_path / "note.md"
    knowledge.write_text(
        "# RAG\nRAG 包括文档切分、向量检索和生成。\n\n# Agent\nAgent Runtime 负责状态管理和工具调用。",
        encoding="utf-8",
    )
    service = RagService.from_file(knowledge, persist_dir=tmp_path / "chroma")
    results = service.search("Agent 工具调用", top_k=1)

    assert results[0]["section"] == "Agent"
    assert results[0]["score"] > 0


@pytest.mark.integration
def test_rag_service_handles_more_than_ten_chunks_with_dashscope_embedding(tmp_path: Path):
    knowledge = tmp_path / "large_note.md"
    sections = [
        f"# Section {index}\n这是第 {index} 段学习资料，包含 RAG、Agent、Memory、Function Calling 的复习内容。"
        for index in range(12)
    ]
    sections.append("# Agent Runtime\nAgent Runtime 负责状态管理、工具调用、循环控制和异常处理。")
    knowledge.write_text("\n\n".join(sections), encoding="utf-8")

    service = RagService.from_file(knowledge, persist_dir=tmp_path / "large_chroma")
    results = service.search("Agent Runtime 工具调用", top_k=1)

    assert results[0]["section"] == "Agent Runtime"
