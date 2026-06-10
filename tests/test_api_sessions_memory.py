from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.memory.db import init_database
from app.memory.repository import MemoryRepository


class FakeGraph:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def invoke(self, state: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append({"state": state, "config": config})
        return {
            "intent": "learn_topic",
            "answer": f"fake answer: {state['message']}",
            "memory_updated": True,
            "traces": [
                {
                    "tool_name": "fake_tool",
                    "tool_input": {"message": state["message"]},
                    "tool_output": {"session_id": state["session_id"]},
                }
            ],
        }


class FailingGraph:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def invoke(self, state: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append({"state": state, "config": config})
        raise RuntimeError("graph failed")


@pytest.fixture()
def client_with_fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "api.db"
    init_database(db_path)
    repo = MemoryRepository(db_path)
    fake_graph = FakeGraph()
    monkeypatch.setattr(routes, "memory_repo", repo)
    monkeypatch.setattr(routes, "graph", fake_graph)
    return TestClient(app), repo, fake_graph


def test_session_routes_create_list_get_delete(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo

    create_response = client.post("/api/sessions")
    assert create_response.status_code == 200
    created = create_response.json()
    assert created["user_id"] == "default"
    assert created["id"]

    list_response = client.get("/api/sessions")
    assert list_response.status_code == 200
    sessions = list_response.json()
    assert [session["id"] for session in sessions] == [created["id"]]

    repo.add_chat_message(created["id"], "user", "hello")
    detail_response = client.get(f"/api/sessions/{created['id']}")
    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["session"]["id"] == created["id"]
    assert detail["messages"][0]["role"] == "user"
    assert detail["messages"][0]["content"] == "hello"

    delete_response = client.delete(f"/api/sessions/{created['id']}")
    assert delete_response.status_code == 200
    assert delete_response.json() == {"deleted": True}
    assert client.get(f"/api/sessions/{created['id']}").status_code == 404


def test_session_routes_return_404_for_missing_session(client_with_fake_repo):
    client, _, _ = client_with_fake_repo

    assert client.get("/api/sessions/missing").status_code == 404
    assert client.delete("/api/sessions/missing").status_code == 404


def test_update_session_rejects_null_non_string_and_blank_title(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo
    session = repo.create_session("default", "original")

    for payload in ({"title": None}, {"title": 123}, {"title": "   "}):
        response = client.put(f"/api/sessions/{session['id']}", json=payload)
        assert response.status_code == 422

    assert repo.get_session(session["id"], "default")["title"] == "original"


def test_update_session_trims_valid_title(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo
    session = repo.create_session("default", "original")

    response = client.put(f"/api/sessions/{session['id']}", json={"title": "  focused plan  "})

    assert response.status_code == 200
    assert response.json()["title"] == "focused plan"
    assert repo.get_session(session["id"], "default")["title"] == "focused plan"


def test_chat_without_session_creates_default_user_session_and_persists_messages(client_with_fake_repo):
    client, repo, fake_graph = client_with_fake_repo

    response = client.post(
        "/api/chat",
        json={"user_id": "ignored-user", "message": "Explain RAG"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == "default"
    assert body["session_id"]
    assert body["answer"] == "fake answer: Explain RAG"
    assert [message["role"] for message in body["messages"]] == ["user", "assistant"]
    assert [message["content"] for message in body["messages"]] == [
        "Explain RAG",
        "fake answer: Explain RAG",
    ]

    sessions = repo.list_sessions("default")
    assert len(sessions) == 1
    assert sessions[0]["id"] == body["session_id"]
    assert repo.list_sessions("ignored-user") == []

    assert len(fake_graph.calls) == 1
    call = fake_graph.calls[0]
    assert call["state"]["user_id"] == "default"
    assert call["state"]["session_id"] == body["session_id"]
    assert call["state"]["message"] == "Explain RAG"
    assert call["state"]["session_messages"] == []
    assert call["config"] == {"configurable": {"thread_id": body["session_id"]}}

    logs = repo.get_agent_logs("default")
    assert len(logs) == 1
    assert logs[0]["tool_name"] == "fake_tool"


def test_chat_with_existing_session_reuses_session_and_limits_context(client_with_fake_repo):
    client, repo, fake_graph = client_with_fake_repo
    session = repo.create_session("default")
    for index in range(25):
        repo.add_chat_message(session["id"], "user" if index % 2 == 0 else "assistant", f"old-{index}")

    response = client.post(
        "/api/chat",
        json={"session_id": session["id"], "message": "new question"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == session["id"]
    assert len(body["messages"]) == 27
    context = fake_graph.calls[0]["state"]["session_messages"]
    assert len(context) == routes.SESSION_MEMORY_LIMIT
    assert context[0]["content"] == "old-5"
    assert context[-1]["content"] == "old-24"


def test_chat_does_not_persist_current_messages_when_graph_fails(client_with_fake_repo, monkeypatch: pytest.MonkeyPatch):
    client, repo, _ = client_with_fake_repo
    failing_graph = FailingGraph()
    monkeypatch.setattr(routes, "graph", failing_graph)
    session = repo.create_session("default")
    repo.add_chat_message(session["id"], "user", "old question")
    before_messages = repo.get_chat_messages(session["id"])

    with pytest.raises(RuntimeError, match="graph failed"):
        client.post("/api/chat", json={"session_id": session["id"], "message": "new question"})

    assert len(failing_graph.calls) == 1
    assert failing_graph.calls[0]["state"]["session_messages"] == before_messages[-routes.SESSION_MEMORY_LIMIT :]
    assert repo.get_chat_messages(session["id"]) == before_messages


def test_chat_with_missing_session_id_returns_404(client_with_fake_repo):
    client, _, fake_graph = client_with_fake_repo

    response = client.post("/api/chat", json={"session_id": "missing", "message": "hello"})

    assert response.status_code == 404
    assert fake_graph.calls == []


def test_profile_get_put_uses_default_user(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo
    repo.save_goal("ignored-user", "wrong", "9h", ["wrong"])

    put_response = client.put(
        "/api/memory/profile",
        json={
            "user_id": "ignored-user",
            "goal": "prepare interview",
            "daily_time": "2h",
            "focus_topics": ["RAG", "Agent"],
        },
    )

    assert put_response.status_code == 200
    assert put_response.json() == {
        "user_id": "default",
        "goal": "prepare interview",
        "daily_time": "2h",
        "focus_topics": ["RAG", "Agent"],
    }
    assert repo.get_profile("ignored-user")["goal"] == "wrong"

    get_response = client.get("/api/memory/profile", params={"user_id": "ignored-user"})
    assert get_response.status_code == 200
    assert get_response.json()["user_id"] == "default"
    assert get_response.json()["goal"] == "prepare interview"


def test_records_crud_basic_paths_use_default_user(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo

    create_response = client.post(
        "/api/memory/records",
        json={
            "user_id": "ignored-user",
            "record_text": "Studied RAG",
            "learned_topics": ["RAG"],
            "weaknesses": ["MRR"],
            "summary": "Need MRR review",
        },
    )
    assert create_response.status_code == 200
    created = create_response.json()
    assert created["user_id"] == "default"
    assert created["record_text"] == "Studied RAG"
    assert created["weaknesses"] == ["MRR"]

    list_response = client.get("/api/memory/records", params={"user_id": "ignored-user"})
    assert list_response.status_code == 200
    assert [record["id"] for record in list_response.json()] == [created["id"]]
    assert repo.list_learning_records("ignored-user") == []

    update_response = client.put(
        f"/api/memory/records/{created['id']}",
        json={"summary": "MRR improved", "weaknesses": []},
    )
    assert update_response.status_code == 200
    assert update_response.json()["summary"] == "MRR improved"
    assert update_response.json()["weaknesses"] == []

    delete_response = client.delete(f"/api/memory/records/{created['id']}")
    assert delete_response.status_code == 200
    assert delete_response.json() == {"deleted": True}
    assert client.delete(f"/api/memory/records/{created['id']}").status_code == 404


def test_quizzes_crud_basic_paths_use_default_user(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo

    create_response = client.post(
        "/api/memory/quizzes",
        json={
            "user_id": "ignored-user",
            "question": "What is RAG?",
            "answer": "Retrieval augmented generation",
            "score": 80,
            "feedback": "Good",
        },
    )
    assert create_response.status_code == 200
    created = create_response.json()
    assert created["user_id"] == "default"
    assert created["score"] == 80

    assert client.get("/api/memory/quizzes", params={"user_id": "ignored-user"}).json()[0]["id"] == created["id"]
    assert repo.list_quiz_results("ignored-user") == []

    update_response = client.put(
        f"/api/memory/quizzes/{created['id']}",
        json={"score": 95, "feedback": "Excellent"},
    )
    assert update_response.status_code == 200
    assert update_response.json()["score"] == 95
    assert update_response.json()["feedback"] == "Excellent"

    delete_response = client.delete(f"/api/memory/quizzes/{created['id']}")
    assert delete_response.status_code == 200
    assert delete_response.json() == {"deleted": True}
    assert client.delete(f"/api/memory/quizzes/{created['id']}").status_code == 404


def test_quiz_score_must_be_between_0_and_100_on_create_and_update(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo

    for score in (-1, 101):
        create_response = client.post(
            "/api/memory/quizzes",
            json={"question": "What is RAG?", "score": score},
        )
        assert create_response.status_code == 422

    quiz_id = repo.save_quiz_result("default", "What is RAG?", "answer", 50, "ok")
    for score in (-1, 101):
        update_response = client.put(f"/api/memory/quizzes/{quiz_id}", json={"score": score})
        assert update_response.status_code == 422

    assert repo.update_quiz_result(quiz_id, "default")["score"] == 50


def test_weaknesses_crud_basic_paths_use_default_user(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo

    create_response = client.post(
        "/api/memory/weaknesses",
        json={
            "user_id": "ignored-user",
            "topic": "MRR",
            "level": 2,
            "source": "manual",
            "mastered": False,
        },
    )
    assert create_response.status_code == 200
    created = create_response.json()
    assert created["user_id"] == "default"
    assert created["topic"] == "MRR"
    assert created["mastered"] is False

    assert client.get("/api/memory/weaknesses", params={"user_id": "ignored-user"}).json()[0]["id"] == created["id"]
    assert repo.list_weaknesses("ignored-user") == []

    update_response = client.put(
        f"/api/memory/weaknesses/{created['id']}",
        json={"level": 4, "mastered": True},
    )
    assert update_response.status_code == 200
    assert update_response.json()["level"] == 4
    assert update_response.json()["mastered"] is True

    delete_response = client.delete(f"/api/memory/weaknesses/{created['id']}")
    assert delete_response.status_code == 200
    assert delete_response.json() == {"deleted": True}
    assert client.delete(f"/api/memory/weaknesses/{created['id']}").status_code == 404


def test_update_weakness_duplicate_topic_returns_conflict(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo
    first = repo.save_weakness("default", "MRR", level=2)
    second = repo.save_weakness("default", "RAG", level=3)

    response = client.put(f"/api/memory/weaknesses/{second['id']}", json={"topic": first["topic"]})

    assert response.status_code == 409
    topics = {weakness["id"]: weakness["topic"] for weakness in repo.list_weaknesses("default")}
    assert topics[first["id"]] == "MRR"
    assert topics[second["id"]] == "RAG"


def test_memory_snapshot_and_logs_ignore_user_id(client_with_fake_repo):
    client, repo, _ = client_with_fake_repo
    repo.save_goal("default", "correct", "1h", ["RAG"])
    repo.save_goal("ignored-user", "wrong", "9h", ["wrong"])
    repo.save_agent_log("default", "learn_topic", "tool", {}, {}, "answer")
    repo.save_agent_log("ignored-user", "make_plan", "other", {}, {}, "wrong")

    memory_response = client.get("/api/memory", params={"user_id": "ignored-user"})
    assert memory_response.status_code == 200
    assert memory_response.json()["profile"]["user_id"] == "default"
    assert memory_response.json()["profile"]["goal"] == "correct"
    assert "logs" not in memory_response.json()

    logs_response = client.get("/api/logs", params={"user_id": "ignored-user"})
    assert logs_response.status_code == 200
    logs = logs_response.json()
    assert len(logs) == 1
    assert logs[0]["intent"] == "learn_topic"
