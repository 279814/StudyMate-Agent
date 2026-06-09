import json
import time
from pathlib import Path

import requests

BASE_URL = "http://127.0.0.1:8000"
USER_ID = f"acceptance-{int(time.time())}"

steps = []


def record(name: str, response: requests.Response) -> dict:
    content_type = response.headers.get("content-type", "")
    try:
        body = response.json() if content_type.startswith("application/json") else response.text
    except Exception:  # noqa: BLE001
        body = response.text
    item = {
        "name": name,
        "status_code": response.status_code,
        "body": body,
    }
    steps.append(item)
    return item


def post_chat(name: str, message: str) -> dict:
    response = requests.post(
        f"{BASE_URL}/api/chat",
        json={"user_id": USER_ID, "message": message},
        timeout=300,
    )
    item = record(name, response)
    response.raise_for_status()
    return item


record("health", requests.get(f"{BASE_URL}/health", timeout=10))

post_chat("make_plan", "我想 14 天准备 AI 应用开发实习面试，每天学习 2 小时")
post_chat("learn_topic", "Agent Runtime 是怎么设计的")
post_chat("review_record", "我今天学了 RAG、Top-K 和 rerank，但是 MRR 还不太懂")
post_chat("generate_quiz", "根据我的薄弱点给我出 5 道自测题")
post_chat(
    "grade_answer",
    "这是我的答案，请帮我评分：MRR 是 Mean Reciprocal Rank，用第一个相关结果的排名倒数评估检索系统，排名越靠前分数越高。",
)

record("memory", requests.get(f"{BASE_URL}/api/memory", params={"user_id": USER_ID}, timeout=30))
record("logs", requests.get(f"{BASE_URL}/api/logs", params={"user_id": USER_ID}, timeout=30))
record("invalid_missing_message", requests.post(f"{BASE_URL}/api/chat", json={"user_id": USER_ID}, timeout=30))

summary = {
    "user_id": USER_ID,
    "steps": steps,
    "checks": {
        "all_expected_success_status": all(item["status_code"] == 200 for item in steps if item["name"] != "invalid_missing_message"),
        "invalid_request_rejected": next(item for item in steps if item["name"] == "invalid_missing_message")["status_code"] == 422,
        "intents": {
            item["name"]: item["body"].get("intent")
            for item in steps
            if item["name"] in {"make_plan", "learn_topic", "review_record", "generate_quiz", "grade_answer"}
            and isinstance(item["body"], dict)
        },
        "trace_counts": {
            item["name"]: len(item["body"].get("traces", []))
            for item in steps
            if item["name"] in {"make_plan", "learn_topic", "review_record", "generate_quiz", "grade_answer"}
            and isinstance(item["body"], dict)
        },
        "memory_weaknesses": [
            weakness.get("topic")
            for weakness in next(item for item in steps if item["name"] == "memory")["body"].get("weaknesses", [])
        ],
        "log_count": len(next(item for item in steps if item["name"] == "logs")["body"]),
    },
}

output_path = Path("scripts/full_acceptance_result.json")
output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary["checks"], ensure_ascii=False, indent=2))
print(output_path)
