import json
from pathlib import Path

import requests

messages = [
    "我想 14 天准备 AI 应用开发实习面试，每天学习 2 小时",
    "Agent Runtime 是怎么设计的",
    "我今天学了 RAG、Top-K 和 rerank，但是 MRR 还不太懂",
    "根据我的薄弱点给我出 5 道自测题",
]

results = []
for message in messages:
    response = requests.post(
        "http://127.0.0.1:8000/api/chat",
        json={"user_id": "default", "message": message},
        timeout=300,
    )
    result = {
        "message": message,
        "status_code": response.status_code,
        "body": response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text,
    }
    results.append(result)
    response.raise_for_status()

output_path = Path("scripts/api_flow_result.json")
output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(output_path)
