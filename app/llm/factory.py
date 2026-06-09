from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import get_settings


def build_chat_model() -> ChatOpenAI:
    settings = get_settings()
    if not settings.llm_base_url or not settings.llm_api_key:
        raise RuntimeError("LLM_BASE_URL and LLM_API_KEY are required for real interaction")
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=0.2,
    )


def build_embeddings() -> OpenAIEmbeddings:
    settings = get_settings()
    if not settings.llm_base_url or not settings.llm_api_key:
        raise RuntimeError("LLM_BASE_URL and LLM_API_KEY are required for real embeddings")
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
        chunk_size=10,
    )
