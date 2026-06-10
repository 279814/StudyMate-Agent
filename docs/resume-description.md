# StudyMate Agent 简历描述

## 推荐写法

**StudyMate Agent：基于 RAG 与记忆机制的个性化学习复盘智能体**  
技术栈：Python、uv、FastAPI、Streamlit、LangChain、LangGraph、SQLite、Chroma、OpenAI-compatible LLM API

- 使用 Python 开发面向技术学习和实习面试备考场景的 AI Agent，支持学习计划生成、知识库问答、学习记录复盘、自测题生成、答案评分和长期记忆更新。
- 基于本地 AI 应用开发面试题文档构建 RAG 知识库，通过 Markdown 解析、标题元数据保留、递归文本切分、Embedding 向量化和 Chroma 持久化检索，实现围绕 RAG、Agent、Function Calling、Memory 等知识点的问答与出题。
- 基于 LangGraph 设计“计划—检索学习—复盘—测评—再规划”的学习闭环，将意图识别、RAG 检索、计划生成、复盘提取、自测题生成和答案评分拆分为可追踪节点。
- 使用 Pydantic Schema 约束学习计划、复盘结果、自测题和评分结果等结构化输出，并在后端增加 JSON 解析与修复流程，提升大模型输出的可解析性和稳定性。
- 使用 SQLite 保存用户学习目标、学习记录、薄弱点、测评结果和 Agent 执行日志，使系统能够在下一轮对话中读取历史记忆，并基于薄弱点动态生成自测题和学习建议。
- 通过 FastAPI 暴露 `/api/chat`、`/api/memory`、`/api/logs` 接口，并使用 Streamlit 搭建演示页面，展示对话结果、当前记忆和每一步工具调用轨迹，便于面试演示与问题排查。

## 简历精简版

StudyMate Agent 是一个面向大学生技术学习和 AI 应用开发面试备考的个性化学习复盘智能体。项目基于 FastAPI + LangGraph 构建 Agent 工作流，使用 Chroma + Embedding 对本地 AI 面试题文档构建 RAG 知识库，并通过 SQLite 维护学习目标、学习记录、薄弱点和评分结果。系统支持从学习计划生成、知识点检索问答、学习复盘、薄弱点出题到答案评分的完整闭环，并记录每一步真实模型调用和检索轨迹。

## 面试介绍

我做的是一个面向大学生技术学习和面试备考的个性化学习复盘 Agent。它不是普通问答机器人，而是围绕长期学习目标形成闭环：用户先输入学习目标，系统生成阶段计划；之后用户提问某个知识点时，系统会从本地 AI 面试题知识库中检索相关 chunk，再让大模型基于上下文回答；用户提交学习记录后，Agent 会提取已学内容和薄弱点并写入 SQLite；后续系统再根据这些薄弱点生成自测题、评分用户回答，并把测评结果继续写入记忆。

整个流程通过 LangGraph 编排，节点包括意图识别、RAG 检索、计划生成、学习复盘、自测题生成和答案评分。用户可见回答都走真实模型或真实检索结果，不用伪造兜底数据。为了方便面试展示，我还做了 FastAPI 接口和 Streamlit 页面，可以直接看到对话结果、当前记忆和执行日志。

## 核心流程讲解

### 1. 数据初始化

项目保留 `data/knowledge/ai_interview.md` 作为源知识库，运行态数据包括：

- `data/chroma/`：Chroma 向量库持久化目录；
- `data/studymate.db`：SQLite 记忆库和执行日志；
- `.env`：真实模型、Embedding、数据库和 Chroma 路径配置。

恢复初始状态时，只清空 SQLite 数据库和 Chroma 向量库，不删除知识库源文档。

### 2. RAG 重新向量化

第一次触发知识点问答时，后端会懒加载 `RagService`：

1. 读取 `data/knowledge/ai_interview.md`；
2. 按 Markdown 标题和递归文本切分生成 chunk；
3. 保留来源文件和章节标题等 metadata；
4. 调用真实 Embedding 模型向量化；
5. 写入 `data/chroma/`；
6. 后续问题通过 Chroma similarity search 检索 Top-K chunk。

### 3. Agent 工作流

`POST /api/chat` 请求进入 LangGraph 后：

1. `route` 节点识别用户意图；
2. `make_plan` 节点生成阶段学习计划并写入用户目标；
3. `learn_topic` 意图先经过 `retrieve` 节点检索知识库，再生成知识点回答；
4. `review_record` 节点提取已学内容和薄弱点，写入学习记录与 weaknesses；
5. `generate_quiz` 节点读取历史薄弱点，生成自测题；
6. `grade_answer` 节点评分用户答案，并写入 quiz result；
7. API 层将每一步 trace 写入 `agent_logs`。

### 4. 记忆机制

SQLite 中主要保存五类数据：

- `user_profile`：用户长期学习目标、每日学习时间和关注主题；
- `learning_records`：学习记录、已学内容、薄弱点和复盘总结；
- `weaknesses`：未掌握知识点及其等级；
- `quiz_results`：自测题回答、分数和反馈；
- `agent_logs`：每次工具调用、输入、输出和最终回答。

这样下一轮对话时，Agent 可以读取历史目标和薄弱点，而不是每次都从零开始。

## 本次冷启动验收记录

本次从初始状态重新跑通了一遍完整流程：

1. 停止项目服务，释放 `8000` / `8501` 端口；
2. 删除 `data/studymate.db` 和 `data/chroma/`；
3. 保留 `data/knowledge/ai_interview.md` 源知识库；
4. 重新启动 FastAPI；
5. 服务启动后自动重建 SQLite schema；
6. 第一次 RAG 问答触发 Markdown 加载、切分、Embedding 和 Chroma 重建；
7. 依次调用学习计划、RAG 问答、学习复盘、自测题生成、答案评分、记忆查询和日志查询接口。

验收结果：

- `make_plan`、`learn_topic`、`review_record`、`generate_quiz`、`grade_answer` 五个核心意图全部返回 200；
- 每个核心步骤均产生 1 条 trace；
- `data/chroma/` 已重新生成；
- `data/studymate.db` 已重新生成；
- SQLite 数据统计：`user_profile=1`、`learning_records=1`、`weaknesses=1`、`quiz_results=1`、`agent_logs=5`；
- memory 中保存了学习目标“14天准备AI应用开发实习面试”；
- weaknesses 中保存了薄弱点 `MRR`；
- logs 中记录了计划生成、RAG 检索、复盘、自测题生成和评分的执行轨迹。

## 面试可讲亮点

1. **不是普通 ChatBot，而是有学习闭环的 Agent**  
   项目围绕计划、学习、复盘、测评和再规划形成闭环，能体现 Agent 应用设计能力。

2. **RAG 链路可落地**  
   从本地 Markdown 知识库到 chunk、Embedding、Chroma 检索、上下文拼接和模型回答，覆盖了 RAG 的核心工程链路。

3. **LangGraph 显式编排流程**  
   用图结构把不同意图拆成节点，避免把所有逻辑堆在一个大函数里，也方便记录 trace 和定位问题。

4. **结构化输出与后端校验**  
   使用 Pydantic 模型约束计划、复盘、题目和评分结果，解决大模型输出格式不稳定的问题。

5. **长期记忆和日志可观测**  
   SQLite 不只保存聊天记录，而是保存目标、学习记录、薄弱点、测评结果和执行日志，能够支撑下一轮个性化建议。

6. **适合传统 Java 后端转 AI 应用方向讲述**  
   虽然项目用 Python 快速实现，但思想和 Java 后端一致：接口层、服务层、数据库、日志、状态流转、异常处理和可观测性都具备，后续可以迁移到 Spring AI / LangChain4j。

## 可扩展方向

- 接入 BM25 或全文检索，做向量检索 + 关键词检索的混合检索；
- 增加 rerank 模型，提高 Top-K chunk 相关性；
- 给 memory 增加过期、掌握状态和删除能力；
- 增加流式输出，提升前端体验；
- 增加用户维度和登录鉴权；
- 将 Python 版本迁移为 Spring Boot + Spring AI 版本，用于 Java 后端岗位展示。
