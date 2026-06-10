# StudyMate Agent 会话持久化与长期记忆优化设计

## 目标

对 StudyMate Agent 做一次以“真实可演示、可持久化、上下文合理”为核心的优化：

1. 对话记录持久化保存；
2. 前端最左侧展示会话列表，名称为创建时间戳，按创建时间降序排序；
3. 点击会话后进入对应会话，并携带该会话记忆继续对话；
4. 页面刷新后不清空当前展示的对话；
5. 固定单用户，不再让前端传入多个用户；
6. 每次模型调用都携带当前会话记忆、数据库长期记忆和本轮 RAG 检索结果；
7. 长期记忆来自数据库，不硬编码，不包含 agent logs 等调试噪声；
8. 前端不展示日志；
9. 前端“当前记忆”改为“长期记忆”，用用户友好的方式展示并支持 CRUD。

## 关键决策

### 使用 SQLite 持久化所有会话与记忆

采用全 SQLite 方案，而不是每个会话新建 JSON 文件。

原因：

- 当前项目已经有 SQLite memory 层；
- 会话、消息、学习记录、测验结果、薄弱点都是结构化数据；
- SQLite 的事务、排序、查询和更新比手写 JSON 文件更稳定；
- 避免文件并发写入、JSON 损坏、重复建文件等问题；
- 符合“能用框架/API 快速完成就不要手搓”的约束。

“不要新建文件”在本设计中解释为：不为每轮对话生成新的本地对话文件，而是更新 SQLite 中对应会话的记录。

## 数据模型设计

### 已有长期记忆表

继续复用已有表：

- `user_profile`：用户简介、目标、每日学习时间、关注主题；
- `learning_records`：学习记录、已学内容、薄弱点、总结；
- `weaknesses`：薄弱点；
- `quiz_results`：测验/评分结果；
- `agent_logs`：执行日志，仅后端保留，不进入长期记忆 prompt，不在前端展示。

### 新增会话表

新增 `chat_sessions`：

```sql
CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
```

说明：

- `id` 使用 UUID；
- `title` 默认为创建时间戳；
- 会话列表按 `created_at DESC` 排序；
- 固定用户为 `default`。

### 新增消息表

新增 `chat_messages`：

```sql
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
);
```

说明：

- `role` 为 `user` 或 `assistant`；
- 每次对话追加两条消息；
- 页面刷新后通过 `session_id` 重新读取消息；
- 当前会话上下文只从该表读取，不混入其他会话。

## 后端 API 设计

### 固定用户 ID

后端定义单用户常量：

```python
DEFAULT_USER_ID = "default"
```

前端不再传 `user_id`，即使传入也会被忽略或不再暴露。

### 会话 API

新增：

- `GET /api/sessions`：返回会话列表，按创建时间降序；
- `POST /api/sessions`：创建新会话，标题为当前时间戳；
- `GET /api/sessions/{session_id}`：返回会话详情和消息；
- `DELETE /api/sessions/{session_id}`：删除会话及其消息。

### Chat API

更新 `POST /api/chat` 请求模型：

```json
{
  "message": "用户输入",
  "session_id": "可选，不传则创建新会话"
}
```

返回模型：

```json
{
  "session_id": "...",
  "intent": "learn_topic",
  "answer": "...",
  "memory_updated": true,
  "messages": [
    {"role": "user", "content": "...", "created_at": "..."},
    {"role": "assistant", "content": "...", "created_at": "..."}
  ]
}
```

处理流程：

1. 如果没有 `session_id`，创建新会话；
2. 保存用户消息；
3. 读取当前会话最近消息作为当前会话记忆；
4. 读取长期记忆：用户简介、学习记录、测验结果、薄弱点；
5. 执行 LangGraph；
6. 保存 assistant 回答；
7. 更新会话 `updated_at`；
8. 返回当前会话消息。

### 长期记忆 API

前端右侧“长期记忆”四个部分都支持 CRUD：

#### 用户简介

- `GET /api/memory/profile`
- `PUT /api/memory/profile`

字段：

- `goal`
- `daily_time`
- `focus_topics`

#### 学习记录

- `GET /api/memory/records`
- `POST /api/memory/records`
- `PUT /api/memory/records/{record_id}`
- `DELETE /api/memory/records/{record_id}`

#### 测验结果

- `GET /api/memory/quizzes`
- `POST /api/memory/quizzes`
- `PUT /api/memory/quizzes/{quiz_id}`
- `DELETE /api/memory/quizzes/{quiz_id}`

#### 薄弱点

- `GET /api/memory/weaknesses`
- `POST /api/memory/weaknesses`
- `PUT /api/memory/weaknesses/{weakness_id}`
- `DELETE /api/memory/weaknesses/{weakness_id}`

## Agent 上下文设计

### 每轮模型调用包含三类上下文

1. **当前会话记忆**
   - 来自 `chat_messages`；
   - 只取当前 session 的最近消息；
   - 不包含历史 RAG chunks；
   - 不包含其他会话。

2. **长期记忆**
   - 来自数据库；
   - 包含用户简介、学习记录、测验结果、薄弱点；
   - 不包含 `agent_logs`；
   - 不硬编码。

3. **本轮 RAG 检索结果**
   - 只在本轮 `learn_topic` 检索时注入；
   - 不保存进会话上下文作为检索历史；
   - 避免重复携带旧检索结果浪费上下文。

### Prompt 拼接结构

统一采用清晰分区：

```text
系统角色：StudyMate Agent 的职责、回答边界、禁止编造规则。

长期记忆：
- 用户简介
- 学习记录
- 测验结果
- 薄弱点

当前会话记忆：
- 最近 N 轮用户/助手消息

本轮 RAG 检索结果：
- section/source/content/score

当前用户输入：
...

输出要求：
- 按当前节点要求输出；
- 结构化节点只输出 JSON；
- 知识库无依据时明确说明。
```

不同节点使用同一上下文原则，但输出要求不同：

- `make_plan`：生成结构化学习计划；
- `learn_topic`：基于长期记忆、会话记忆和本轮 RAG 回答；
- `review_record`：基于学习记录提取长期记忆；
- `generate_quiz`：优先基于薄弱点和测验结果生成题目；
- `grade_answer`：基于用户答案和长期薄弱点给出评分。

## 前端设计

### 三栏布局

使用 Streamlit `st.columns([1, 2, 1.3])`：

1. **左侧：对话记录**
   - 标题：对话记录；
   - 新建会话按钮；
   - 会话列表按创建时间降序；
   - 每个会话显示创建时间戳；
   - 点击会话后加载该会话消息；
   - 页面刷新后保留当前 `session_id`。

2. **中间：Agent 对话**
   - 显示当前会话消息；
   - 输入框发送消息；
   - 不显示日志；
   - 请求后端 `/api/chat`，传当前 `session_id`；
   - 返回后刷新当前会话消息。

3. **右侧：长期记忆**
   - 标题：长期记忆；
   - 不使用 `st.json`；
   - 分为：用户简介、学习记录、测验结果、薄弱点；
   - 每个部分用表单、卡片、按钮展示；
   - 支持新增、编辑、删除、刷新。

### 刷新不丢当前会话

使用 `st.session_state.active_session_id` 保存当前会话 ID。页面刷新时：

1. 请求 `/api/sessions`；
2. 如果 `active_session_id` 仍存在，继续加载该会话；
3. 如果不存在，选择最新会话；
4. 如果没有会话，创建新会话或等待用户新建。

## 错误处理

- 会话不存在：返回 404，前端切换到最新会话；
- 请求模型失败：用户消息已保存，assistant 返回错误提示并保存，方便恢复上下文；
- 长期记忆 CRUD 失败：前端展示友好错误；
- RAG 检索失败：直接暴露真实错误，不伪造答案；
- JSON 结构化输出失败：沿用已有 JSON 修复逻辑。

## 测试设计

### 自动化测试

新增或更新：

- `tests/test_memory.py`
  - 会话创建；
  - 消息追加；
  - 会话按创建时间倒序；
  - 删除会话级联删除消息；
  - 长期记忆 CRUD。

- `tests/test_router.py`
  - 保持原有意图识别测试。

- `tests/test_live_smoke.py`
  - 使用固定用户和 session_id；
  - 验证一次复盘能写入长期记忆。

### 手动验收

1. 启动后端；
2. 启动前端；
3. 新建会话并发送消息；
4. 刷新页面，当前会话仍展示；
5. 新建第二个会话，左侧按创建时间倒序；
6. 点击旧会话，消息恢复；
7. 复盘学习记录，右侧长期记忆出现新记录和薄弱点；
8. 在右侧新增、编辑、删除一条学习记录；
9. 前端不显示日志；
10. 后端 logs 仍可保留但不注入 prompt。

## 非目标

本次不做：

- 多用户登录；
- 权限系统；
- 复杂富文本编辑器；
- RAG 混合检索或 rerank；
- 流式输出；
- 外部文件形式的每会话 JSON 存储。

这些可以作为后续迭代。
