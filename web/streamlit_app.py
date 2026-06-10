from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 10
CHAT_TIMEOUT = 120
SESSION_QUERY_PARAM = "session_id"


@dataclass
class ApiResult:
    ok: bool
    data: Any = None
    status_code: int | None = None


st.set_page_config(page_title="StudyMate Agent", layout="wide")
st.title("StudyMate Agent")
st.caption("基于 LangChain 与 LangGraph 的个性化学习复盘智能体")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] {
        gap: 1.4rem;
    }
    button[kind="secondary"], button[kind="primary"] {
        border-radius: 0.65rem;
    }
    div[data-testid="stExpander"] {
        border-radius: 0.85rem;
        border-color: rgba(80, 70, 50, 0.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

def get_query_session_id() -> str | None:
    value = st.query_params.get(SESSION_QUERY_PARAM)
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    session_id = str(value).strip()
    return session_id or None


def set_active_session(session_id: str | None, *, persist_query: bool = True) -> None:
    st.session_state.active_session_id = session_id
    if not persist_query:
        return
    if session_id:
        st.query_params[SESSION_QUERY_PARAM] = session_id
    elif SESSION_QUERY_PARAM in st.query_params:
        del st.query_params[SESSION_QUERY_PARAM]


query_session_id = get_query_session_id()
if query_session_id:
    st.session_state.active_session_id = query_session_id
elif "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None
if "_api_connection_warning_shown" not in st.session_state:
    st.session_state._api_connection_warning_shown = False
st.session_state._api_connection_warning_shown = False


def show_notice() -> None:
    notice = st.session_state.get("_notice")
    if not notice:
        return
    kind, message = notice
    if kind == "success":
        st.success(message)
    elif kind == "warning":
        st.warning(message)
    else:
        st.error(message)
    del st.session_state["_notice"]


def set_notice(kind: str, message: str) -> None:
    st.session_state._notice = (kind, message)


def endpoint(path: str) -> str:
    return f"{API_BASE}{path}"


def path_id(value: Any) -> str:
    return quote(str(value), safe="")


def response_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = response.text
    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
    else:
        detail = payload
    text = str(detail)
    return text if len(text) <= 600 else f"{text[:600]}..."


def api_request(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT,
    with_status: bool = False,
) -> Any:
    request_kwargs: dict[str, Any] = {"timeout": timeout}
    if payload is not None:
        request_kwargs["json"] = payload
    try:
        response = requests.request(method, endpoint(path), **request_kwargs)
    except requests.exceptions.ConnectionError:
        if not st.session_state._api_connection_warning_shown:
            st.warning("无法连接后端服务。请先运行：uv run uvicorn app.main:app --reload")
            st.session_state._api_connection_warning_shown = True
        return ApiResult(ok=False) if with_status else None
    except requests.exceptions.Timeout:
        st.warning(f"请求超时：{method} {path}")
        return ApiResult(ok=False) if with_status else None
    except requests.exceptions.RequestException as exc:
        st.error(f"请求失败：{exc}")
        return ApiResult(ok=False) if with_status else None

    if not response.ok:
        st.error(f"请求失败：{method} {path} ({response.status_code}) - {response_detail(response)}")
        return ApiResult(ok=False, status_code=response.status_code) if with_status else None

    if not response.content:
        return ApiResult(ok=True, data={}, status_code=response.status_code) if with_status else {}
    try:
        data = response.json()
    except ValueError:
        st.error(f"响应不是合法 JSON：{method} {path}")
        return ApiResult(ok=False, status_code=response.status_code) if with_status else None
    return ApiResult(ok=True, data=data, status_code=response.status_code) if with_status else data


def api_get(path: str, timeout: int = REQUEST_TIMEOUT) -> Any:
    return api_request("GET", path, timeout=timeout)


def api_get_result(path: str, timeout: int = REQUEST_TIMEOUT) -> ApiResult:
    return api_request("GET", path, timeout=timeout, with_status=True)


def api_post(path: str, payload: dict[str, Any] | None = None, timeout: int = REQUEST_TIMEOUT) -> Any:
    return api_request("POST", path, payload=payload, timeout=timeout)


def api_put(path: str, payload: dict[str, Any], timeout: int = REQUEST_TIMEOUT) -> Any:
    return api_request("PUT", path, payload=payload, timeout=timeout)


def api_delete(path: str, timeout: int = REQUEST_TIMEOUT) -> Any:
    return api_request("DELETE", path, timeout=timeout)


def api_delete_result(path: str, timeout: int = REQUEST_TIMEOUT) -> ApiResult:
    return api_request("DELETE", path, timeout=timeout, with_status=True)


def load_sessions() -> list[dict[str, Any]] | None:
    data = api_get("/api/sessions")
    if data is None:
        return None
    if not isinstance(data, list):
        st.warning("会话列表响应格式异常，已保留当前会话选择。")
        return None
    return [session for session in data if isinstance(session, dict)]


def ensure_active_session(sessions: list[dict[str, Any]] | None) -> str | None:
    active_session_id = st.session_state.get("active_session_id")
    query_session_id = get_query_session_id()
    if sessions is None:
        return active_session_id

    session_ids = [str(session.get("id")) for session in sessions if session.get("id")]
    if active_session_id in session_ids:
        set_active_session(active_session_id)
        return active_session_id
    if query_session_id and active_session_id == query_session_id:
        # Keep the URL-selected session until the detail endpoint proves it is gone.
        # This avoids clearing the current conversation during refresh/list timing gaps.
        set_active_session(active_session_id)
        return active_session_id
    if active_session_id:
        set_active_session(None)
        return None
    set_active_session(session_ids[0] if session_ids else None)
    return st.session_state.active_session_id


def load_messages(session_id: str | None) -> list[dict[str, Any]] | None:
    if not session_id:
        return []
    result = api_get_result(f"/api/sessions/{path_id(session_id)}")
    if not result.ok:
        if result.status_code == 404:
            set_active_session(None)
            st.warning("当前会话已不存在，已清空会话选择。")
        return None
    data = result.data
    if not isinstance(data, dict):
        st.warning("会话详情响应格式异常，已保留当前会话选择。")
        return None
    messages = data.get("messages", [])
    if not isinstance(messages, list):
        st.warning("会话消息响应格式异常，已保留当前会话选择。")
        return None
    return [message for message in messages if isinstance(message, dict)]


def split_csv(value: str | list[Any] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    normalized = value.replace("，", ",")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def join_csv(items: Any) -> str:
    if not isinstance(items, list):
        return ""
    return ", ".join(str(item) for item in items if str(item).strip())


def require_text(value: str, label: str) -> bool:
    if value.strip():
        return True
    st.warning(f"请填写{label}。")
    return False


def create_session() -> None:
    session = api_post("/api/sessions")
    if isinstance(session, dict) and session.get("id"):
        set_active_session(str(session["id"]))
        set_notice("success", "已新建会话。")
        st.rerun()


def render_sessions(sessions: list[dict[str, Any]] | None, active_session_id: str | None) -> None:
    if st.button("新建会话", use_container_width=True, type="primary"):
        create_session()

    st.divider()
    if sessions is None:
        st.caption("会话列表暂时无法加载，已保留当前会话选择。")
        return
    if not sessions:
        st.caption("暂无会话。发送第一条消息或点击新建会话开始。")
        return

    for session in sessions:
        session_id = str(session.get("id", ""))
        if not session_id:
            continue
        label = str(session.get("title") or session.get("created_at") or session_id)
        select_col, delete_col = st.columns([0.72, 0.28])
        with select_col:
            if st.button(
                label,
                key=f"select_session_{session_id}",
                use_container_width=True,
                type="primary" if session_id == active_session_id else "secondary",
            ):
                set_active_session(session_id)
                st.rerun()
        with delete_col:
            if st.button("删除", key=f"delete_session_{session_id}", use_container_width=True):
                result = api_delete_result(f"/api/sessions/{path_id(session_id)}")
                if result.ok or result.status_code == 404:
                    if st.session_state.get("active_session_id") == session_id:
                        set_active_session(None)
                    notice = "当前会话已不存在，已清空会话选择。" if result.status_code == 404 else "已删除会话。"
                    set_notice("success", notice)
                    st.rerun()


def render_chat(active_session_id: str | None) -> None:
    if active_session_id:
        st.caption(f"当前会话：{active_session_id}")
    else:
        st.caption("当前没有选中的会话。发送消息时后端会自动创建新会话。")

    messages = load_messages(active_session_id)
    if messages is None:
        messages = []
    elif active_session_id and not messages:
        st.info("这个会话还没有消息。")

    for message in messages:
        role = message.get("role", "assistant")
        role = role if role in {"user", "assistant"} else "assistant"
        with st.chat_message(role):
            st.markdown(str(message.get("content", "")))

    user_input = st.chat_input("输入学习目标、知识点问题、复盘记录或自测请求")
    if user_input:
        payload: dict[str, Any] = {"message": user_input}
        if st.session_state.get("active_session_id"):
            payload["session_id"] = st.session_state.active_session_id
        with st.spinner("Agent 正在思考..."):
            data = api_post("/api/chat", payload, timeout=CHAT_TIMEOUT)
        if isinstance(data, dict) and data.get("session_id"):
            set_active_session(str(data["session_id"]))
            st.rerun()


def render_profile() -> None:
    with st.expander("用户简介", expanded=True):
        profile = api_get("/api/memory/profile")
        if not isinstance(profile, dict):
            st.caption("暂时无法加载用户简介。")
            return
        with st.form("profile_form"):
            goal = st.text_area("学习目标", value=str(profile.get("goal") or ""), height=90)
            daily_time = st.text_input("每日可用时间", value=str(profile.get("daily_time") or ""))
            focus_topics = st.text_input("关注主题（逗号分隔）", value=join_csv(profile.get("focus_topics")))
            submitted = st.form_submit_button("保存用户简介", type="primary", use_container_width=True)
        if submitted:
            result = api_put(
                "/api/memory/profile",
                {
                    "goal": goal,
                    "daily_time": daily_time,
                    "focus_topics": split_csv(focus_topics),
                },
            )
            if result is not None:
                set_notice("success", "用户简介已保存。")
                st.rerun()


def render_record_form(prefix: str, record: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    record = record or {}
    record_text = st.text_area(
        "记录内容",
        value=str(record.get("record_text") or ""),
        height=95,
        key=f"{prefix}_record_text",
    )
    learned_topics = st.text_input(
        "已学主题（逗号分隔）",
        value=join_csv(record.get("learned_topics")),
        key=f"{prefix}_learned_topics",
    )
    weaknesses = st.text_input(
        "暴露薄弱点（逗号分隔）",
        value=join_csv(record.get("weaknesses")),
        key=f"{prefix}_weaknesses",
    )
    summary = st.text_area("摘要", value=str(record.get("summary") or ""), height=75, key=f"{prefix}_summary")
    submitted = st.form_submit_button("保存", type="primary", use_container_width=True)
    return submitted, {
        "record_text": record_text,
        "learned_topics": split_csv(learned_topics),
        "weaknesses": split_csv(weaknesses),
        "summary": summary,
    }


def render_learning_records() -> None:
    with st.expander("学习记录", expanded=False):
        with st.form("record_create_form"):
            submitted, payload = render_record_form("create_record")
        if submitted:
            if require_text(str(payload["record_text"]), "记录内容"):
                result = api_post("/api/memory/records", payload)
                if result is not None:
                    set_notice("success", "学习记录已新增。")
                    st.rerun()

        records = api_get("/api/memory/records")
        if not isinstance(records, list):
            st.caption("暂时无法加载学习记录。")
            return
        if not records:
            st.caption("暂无学习记录。")
            return

        st.divider()
        for record in records:
            if not isinstance(record, dict):
                continue
            record_id = record.get("id")
            title = str(record.get("summary") or record.get("created_at") or f"记录 {record_id}")
            with st.container(border=True):
                st.markdown(f"**{title}**")
                if record.get("created_at"):
                    st.caption(f"创建时间：{record['created_at']}")
                with st.form(f"record_update_form_{record_id}"):
                    submitted, payload = render_record_form(f"record_{record_id}", record)
                if submitted:
                    if require_text(str(payload["record_text"]), "记录内容"):
                        result = api_put(f"/api/memory/records/{path_id(record_id)}", payload)
                        if result is not None:
                            set_notice("success", "学习记录已更新。")
                            st.rerun()
                if st.button("删除记录", key=f"record_delete_{record_id}", use_container_width=True):
                    result = api_delete(f"/api/memory/records/{path_id(record_id)}")
                    if result is not None:
                        set_notice("success", "学习记录已删除。")
                        st.rerun()


def render_quiz_form(prefix: str, quiz: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    quiz = quiz or {}
    question = st.text_area("题目", value=str(quiz.get("question") or ""), height=85, key=f"{prefix}_question")
    answer = st.text_area("作答", value=str(quiz.get("answer") or ""), height=85, key=f"{prefix}_answer")
    score = st.number_input(
        "得分",
        min_value=0,
        max_value=100,
        value=int(quiz.get("score") if quiz.get("score") is not None else 0),
        step=1,
        key=f"{prefix}_score",
    )
    feedback = st.text_area("反馈", value=str(quiz.get("feedback") or ""), height=75, key=f"{prefix}_feedback")
    submitted = st.form_submit_button("保存", type="primary", use_container_width=True)
    return submitted, {"question": question, "answer": answer, "score": int(score), "feedback": feedback}


def render_quizzes() -> None:
    with st.expander("测验结果", expanded=False):
        with st.form("quiz_create_form"):
            submitted, payload = render_quiz_form("create_quiz")
        if submitted:
            if require_text(str(payload["question"]), "题目"):
                result = api_post("/api/memory/quizzes", payload)
                if result is not None:
                    set_notice("success", "测验结果已新增。")
                    st.rerun()

        quizzes = api_get("/api/memory/quizzes")
        if not isinstance(quizzes, list):
            st.caption("暂时无法加载测验结果。")
            return
        if not quizzes:
            st.caption("暂无测验结果。")
            return

        st.divider()
        for quiz in quizzes:
            if not isinstance(quiz, dict):
                continue
            quiz_id = quiz.get("id")
            title = str(quiz.get("question") or quiz.get("created_at") or f"测验 {quiz_id}")
            with st.container(border=True):
                st.markdown(f"**{title[:80]}**")
                if quiz.get("created_at"):
                    st.caption(f"创建时间：{quiz['created_at']}")
                with st.form(f"quiz_update_form_{quiz_id}"):
                    submitted, payload = render_quiz_form(f"quiz_{quiz_id}", quiz)
                if submitted:
                    if require_text(str(payload["question"]), "题目"):
                        result = api_put(f"/api/memory/quizzes/{path_id(quiz_id)}", payload)
                        if result is not None:
                            set_notice("success", "测验结果已更新。")
                            st.rerun()
                if st.button("删除测验", key=f"quiz_delete_{quiz_id}", use_container_width=True):
                    result = api_delete(f"/api/memory/quizzes/{path_id(quiz_id)}")
                    if result is not None:
                        set_notice("success", "测验结果已删除。")
                        st.rerun()


def render_weakness_form(prefix: str, weakness: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    weakness = weakness or {}
    topic = st.text_input("主题", value=str(weakness.get("topic") or ""), key=f"{prefix}_topic")
    level = st.slider(
        "薄弱等级",
        min_value=1,
        max_value=5,
        value=int(weakness.get("level") or 1),
        key=f"{prefix}_level",
    )
    source = st.text_input("来源", value=str(weakness.get("source") or "manual"), key=f"{prefix}_source")
    mastered = st.checkbox("已掌握", value=bool(weakness.get("mastered", False)), key=f"{prefix}_mastered")
    submitted = st.form_submit_button("保存", type="primary", use_container_width=True)
    return submitted, {"topic": topic, "level": int(level), "source": source, "mastered": bool(mastered)}


def render_weaknesses() -> None:
    with st.expander("薄弱点", expanded=False):
        with st.form("weakness_create_form"):
            submitted, payload = render_weakness_form("create_weakness")
        if submitted:
            if require_text(str(payload["topic"]), "主题"):
                result = api_post("/api/memory/weaknesses", payload)
                if result is not None:
                    set_notice("success", "薄弱点已保存。")
                    st.rerun()

        weaknesses = api_get("/api/memory/weaknesses")
        if not isinstance(weaknesses, list):
            st.caption("暂时无法加载薄弱点。")
            return
        if not weaknesses:
            st.caption("暂无薄弱点。")
            return

        st.divider()
        for weakness in weaknesses:
            if not isinstance(weakness, dict):
                continue
            weakness_id = weakness.get("id")
            status = "已掌握" if weakness.get("mastered") else "待巩固"
            title = f"{weakness.get('topic') or f'薄弱点 {weakness_id}'} · L{weakness.get('level', 1)} · {status}"
            with st.container(border=True):
                st.markdown(f"**{title}**")
                if weakness.get("last_seen_at"):
                    st.caption(f"最近出现：{weakness['last_seen_at']}")
                with st.form(f"weakness_update_form_{weakness_id}"):
                    submitted, payload = render_weakness_form(f"weakness_{weakness_id}", weakness)
                if submitted:
                    if require_text(str(payload["topic"]), "主题"):
                        result = api_put(f"/api/memory/weaknesses/{path_id(weakness_id)}", payload)
                        if result is not None:
                            set_notice("success", "薄弱点已更新。")
                            st.rerun()
                if st.button("删除薄弱点", key=f"weakness_delete_{weakness_id}", use_container_width=True):
                    result = api_delete(f"/api/memory/weaknesses/{path_id(weakness_id)}")
                    if result is not None:
                        set_notice("success", "薄弱点已删除。")
                        st.rerun()


def render_memory() -> None:
    render_profile()
    render_learning_records()
    render_quizzes()
    render_weaknesses()


show_notice()
sessions = load_sessions()
active_session_id = ensure_active_session(sessions)

left, center, right = st.columns([1, 2, 1.35])

with left:
    st.subheader("对话记录")
    render_sessions(sessions, active_session_id)

with center:
    st.subheader("Agent 对话")
    render_chat(st.session_state.get("active_session_id"))

with right:
    st.subheader("长期记忆")
    render_memory()
