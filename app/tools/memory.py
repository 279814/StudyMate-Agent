from app.memory.repository import MemoryRepository


def build_memory_context(repo: MemoryRepository, user_id: str) -> dict:
    snapshot = repo.get_memory_snapshot(user_id)
    weaknesses = [item["topic"] for item in snapshot.get("weaknesses", [])]
    recent = snapshot.get("recent_records", [])[:3]
    return {"profile": snapshot.get("profile", {}), "weaknesses": weaknesses, "recent_records": recent}
