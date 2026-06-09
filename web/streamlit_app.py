import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"
USER_ID = "default"

st.set_page_config(page_title="StudyMate Agent", page_icon="📚", layout="wide")
st.title("📚 StudyMate Agent")
st.caption("基于 LangChain 与 LangGraph 的个性化学习复盘智能体")

if "messages" not in st.session_state:
    st.session_state.messages = []

left, right = st.columns([2, 1])

with left:
    st.subheader("Agent 对话")
    for item in st.session_state.messages:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    user_input = st.chat_input("输入学习目标、知识点问题、复盘记录或自测请求")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        try:
            response = requests.post(
                f"{API_BASE}/api/chat",
                json={"user_id": USER_ID, "message": user_input},
                timeout=90,
            )
            response.raise_for_status()
            data = response.json()
            answer = data["answer"]
        except Exception as exc:  # noqa: BLE001
            answer = f"请求失败：{exc}\n\n请确认 FastAPI 服务已启动，并且 .env 已配置真实模型凭据。"
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

with right:
    st.subheader("当前记忆")
    try:
        memory = requests.get(f"{API_BASE}/api/memory", params={"user_id": USER_ID}, timeout=10).json()
        st.json(memory)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"记忆加载失败：{exc}")

    st.subheader("执行日志")
    try:
        logs = requests.get(f"{API_BASE}/api/logs", params={"user_id": USER_ID}, timeout=10).json()
        st.json(logs[:5])
    except Exception as exc:  # noqa: BLE001
        st.warning(f"日志加载失败：{exc}")
