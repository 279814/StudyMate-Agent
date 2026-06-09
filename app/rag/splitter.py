from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]


def split_markdown(text: str, source: str) -> list[Document]:
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS)
    header_docs = header_splitter.split_text(text)
    char_splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    docs = char_splitter.split_documents(header_docs)

    for doc in docs:
        doc.metadata["source"] = source
        doc.metadata["section"] = (
            doc.metadata.get("h4")
            or doc.metadata.get("h3")
            or doc.metadata.get("h2")
            or doc.metadata.get("h1")
            or "未分类"
        )
    return docs
