from pathlib import Path


def load_markdown(path: str | Path) -> str:
    markdown_path = Path(path)
    return markdown_path.read_text(encoding="utf-8") if markdown_path.exists() else ""
