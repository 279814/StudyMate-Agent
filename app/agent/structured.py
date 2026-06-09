import json
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def invoke_structured_json(
    model: BaseChatModel,
    prompt: ChatPromptTemplate,
    schema_type: type[T],
    variables: dict,
) -> T:
    schema = schema_type.model_json_schema()
    json_instruction = (
        "\n\n请严格只输出一个 JSON object，不要输出 Markdown、解释文字或代码块。"
        f"\nJSON Schema：{json.dumps(schema, ensure_ascii=False)}"
    )
    messages = prompt.invoke(variables).to_messages()
    messages[-1].content = str(messages[-1].content) + json_instruction
    raw = model.invoke(messages).content
    try:
        return schema_type.model_validate_json(_extract_json_object(str(raw)))
    except Exception as first_error:  # noqa: BLE001
        repair_prompt = (
            "下面内容没有通过 JSON Schema 校验。请基于原始内容修复为合法 JSON object，"
            "只能输出 JSON，不要输出解释。\n"
            f"JSON Schema：{json.dumps(schema, ensure_ascii=False)}\n"
            f"原始内容：{raw}\n"
            f"校验错误：{first_error}"
        )
        repaired = model.invoke(repair_prompt).content
        return schema_type.model_validate_json(_extract_json_object(str(repaired)))


def _extract_json_object(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned.removeprefix("```json").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```").strip()
    if cleaned.endswith("```"):
        cleaned = cleaned.removesuffix("```").strip()

    start = cleaned.find("{")
    if start < 0:
        raise ValueError("model output does not contain a JSON object")

    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(cleaned[start:])
    if not isinstance(obj, dict):
        raise ValueError("model output JSON root must be an object")
    return json.dumps(obj, ensure_ascii=False)
