from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    llm_base_url: str = Field(default="", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="qwen3.7-max", alias="LLM_MODEL")
    embedding_model: str = Field(default="text-embedding-v4", alias="EMBEDDING_MODEL")
    knowledge_file: str = Field(default="data/knowledge/ai_interview.md", alias="KNOWLEDGE_FILE")
    database_path: str = Field(default="data/studymate.db", alias="DATABASE_PATH")
    chroma_dir: str = Field(default="data/chroma", alias="CHROMA_DIR")

    @property
    def knowledge_path(self) -> Path:
        return Path(self.knowledge_file)

    @property
    def db_path(self) -> Path:
        return Path(self.database_path)

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
