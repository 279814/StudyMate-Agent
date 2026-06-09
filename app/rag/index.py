from pathlib import Path

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


def build_embeddings() -> OpenAIEmbeddings:
    settings = get_settings()
    if not settings.llm_api_key or not settings.llm_base_url:
        raise RuntimeError("LLM_BASE_URL and LLM_API_KEY are required for real embeddings")
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
        chunk_size=10,
    )


def build_or_load_index(docs, persist_dir: str | Path) -> Chroma:
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)
    embeddings = build_embeddings()
    return Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=str(persist_path),
    )
