from pathlib import Path

from app.rag.index import build_or_load_index
from app.rag.loader import load_markdown
from app.rag.splitter import split_markdown


class RagService:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    @classmethod
    def from_file(cls, path: str | Path, persist_dir: str | Path):
        text = load_markdown(path)
        docs = split_markdown(text, source=str(path))
        return cls(build_or_load_index(docs, persist_dir))

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        docs = self.vectorstore.similarity_search_with_score(query, k=top_k)
        return [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "section": doc.metadata.get("section", "未分类"),
                "score": round(float(1 / (1 + score)), 4),
            }
            for doc, score in docs
        ]
