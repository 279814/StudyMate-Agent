# StudyMate Agent

StudyMate Agent 是一个基于 RAG 与记忆机制的个性化学习复盘智能体，面向大学生技术学习和实习面试备考场景。

## 核心能力

- 学习目标拆解：根据用户目标生成阶段学习计划。
- RAG 知识检索：从本地 AI 面试题知识库检索相关内容。
- 学习记录复盘：提取已学内容和薄弱点。
- 自测题生成：根据薄弱点生成面试自测题。
- 回答评分：通过真实模型对用户答案进行评分。
- Memory 记忆：保存学习目标、薄弱点、学习记录和测评结果。
- 执行日志：记录每次意图识别、检索与模型调用结果。

## 技术栈

- Python
- uv
- FastAPI
- Streamlit
- LangChain
- LangGraph
- SQLite
- Chroma
- pytest

## 真实模型要求

本项目的用户可见回答、学习计划、复盘、自测题和评分都必须走真实模型调用或真实检索结果，不允许使用虚假回答或伪造兜底内容。

推荐使用阿里云 DashScope OpenAI-compatible 接口：

```env
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_API_KEY=你的真实 API Key
LLM_MODEL=qwen3.7-max
EMBEDDING_MODEL=text-embedding-v4
```

如果 `.env` 中没有配置真实 `LLM_API_KEY`，涉及模型调用和向量检索的接口会报错，这是预期行为。

## 启动方式

安装依赖：

```bash
uv sync
```

复制配置：

```bash
cp .env.example .env
```

填写 `.env` 中的真实 API Key 后，启动后端：

```bash
uv run uvicorn app.main:app --reload
```

另开一个终端启动前端：

```bash
uv run streamlit run web/streamlit_app.py
```

## 测试

运行不依赖真实模型的单元测试：

```bash
uv run pytest -m "not integration" -v
```

运行真实模型集成测试：

```bash
uv run pytest -m integration -v
```

## 示例输入

```text
我想 14 天准备 AI 应用开发实习面试，每天学习 2 小时。
```

```text
Agent Runtime 是怎么设计的？
```

```text
我今天学了 RAG 流程、chunk size 和 rerank，但是 MRR 还不太懂。
```

```text
根据我的薄弱点给我出 5 道自测题。
```

## 项目亮点

1. 使用 LangGraph 显式建模学习闭环，节点职责清晰。
2. 使用 LangChain 统一真实模型调用、结构化输出和检索链路。
3. 将学习计划、复盘、自测、评分和记忆读写拆成独立模块。
4. 使用 SQLite 保存长期学习目标与薄弱点，形成可追踪的个性化学习历史。
5. 通过执行日志展示每一步真实调用，便于面试讲解与调试。

## Git 管理约定

- 每完成一个核心任务提交一次。
- 保持 `.env`、运行时数据库和向量库不进入 Git。
- 演示前运行 `git status --short`，确认工作区干净。
