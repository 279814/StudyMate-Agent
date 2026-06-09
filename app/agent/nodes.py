from langchain_core.output_parsers import StrOutputParser

from app.agent.prompts import build_grade_prompt, build_learn_prompt, build_plan_prompt, build_quiz_prompt, build_review_prompt
from app.agent.router import detect_intent
from app.agent.schemas import GradeResult, IntentType, QuizQuestion, ReviewResult, StudyPlan
from app.agent.state import StudyMateState
from app.llm.factory import build_chat_model
from app.tools.memory import build_memory_context
from app.tools.plan import build_local_plan
from app.tools.quiz import default_expected_points, generate_quiz, grade_answer
from app.tools.review import extract_learning_signals


def route_node(state: StudyMateState) -> StudyMateState:
    return {"intent": detect_intent(state["message"]), "traces": []}


def retrieve_node(state: StudyMateState) -> StudyMateState:
    rag_service = state.get("rag_service")
    if rag_service is None:
        return {"retrieved_chunks": []}
    chunks = rag_service.search(state["message"], top_k=5)
    return {
        "retrieved_chunks": chunks,
        "traces": [
            {
                "tool_name": "rag_retriever",
                "tool_input": {"query": state["message"], "top_k": 5},
                "tool_output": {"chunks": chunks},
            }
        ],
    }


def plan_node(state: StudyMateState) -> StudyMateState:
    model = build_chat_model()
    fallback_plan = build_local_plan(state["message"])
    prompt = build_plan_prompt()
    chain = prompt | model.with_structured_output(StudyPlan)
    plan = chain.invoke({"message": state["message"]})

    memory_repo = state.get("memory_repo")
    if memory_repo is not None:
        memory_repo.save_goal(state["user_id"], plan.goal, plan.daily_time, plan.focus_topics)

    return {
        "answer": plan.model_dump_json(ensure_ascii=False, indent=2),
        "memory_updated": True,
        "traces": [
            {
                "tool_name": "plan_chain",
                "tool_input": {"message": state["message"], "fallback_topics": fallback_plan.focus_topics},
                "tool_output": plan.model_dump(),
            }
        ],
    }


def review_node(state: StudyMateState) -> StudyMateState:
    model = build_chat_model()
    signals = extract_learning_signals(state["message"])
    prompt = build_review_prompt()
    chain = prompt | model.with_structured_output(ReviewResult)
    result = chain.invoke({"message": state["message"], "signals": signals.model_dump_json(ensure_ascii=False)})

    memory_repo = state.get("memory_repo")
    if memory_repo is not None:
        memory_repo.save_learning_record(
            user_id=state["user_id"],
            record_text=state["message"],
            learned_topics=result.learned,
            weaknesses=result.weaknesses,
            summary=result.summary,
        )

    return {
        "answer": result.model_dump_json(ensure_ascii=False, indent=2),
        "memory_updated": True,
        "traces": [
            {
                "tool_name": "review_chain",
                "tool_input": {"message": state["message"], "signals": signals.model_dump()},
                "tool_output": result.model_dump(),
            }
        ],
    }


def learn_node(state: StudyMateState) -> StudyMateState:
    model = build_chat_model()
    memory_repo = state.get("memory_repo")
    memory = build_memory_context(memory_repo, state["user_id"]) if memory_repo is not None else {}
    chunks = state.get("retrieved_chunks", [])
    context = "\n\n".join(f"[{item['section']}] {item['content']}" for item in chunks) or "知识库中没有找到明确依据。"
    prompt = build_learn_prompt()
    chain = prompt | model | StrOutputParser()
    answer = chain.invoke({"message": state["message"], "memory": memory, "context": context})
    return {"answer": answer}


def quiz_node(state: StudyMateState) -> StudyMateState:
    model = build_chat_model()
    memory_repo = state.get("memory_repo")
    memory = build_memory_context(memory_repo, state["user_id"]) if memory_repo is not None else {}
    weaknesses = memory.get("weaknesses", [])
    fallback_questions = generate_quiz(weaknesses, count=5)
    prompt = build_quiz_prompt()
    structured_model = model.with_structured_output(list[QuizQuestion])
    questions = (prompt | structured_model).invoke({"weaknesses": weaknesses or ["RAG", "Agent", "Memory"]})
    if not questions:
        questions = fallback_questions
    answer = "\n".join(f"{question.id}. {question.question}\n参考要点：{'、'.join(question.expected_points)}" for question in questions)
    return {
        "answer": answer,
        "traces": [
            {
                "tool_name": "quiz_chain",
                "tool_input": {"weaknesses": weaknesses},
                "tool_output": {"questions": [question.model_dump() for question in questions]},
            }
        ],
    }


def grade_node(state: StudyMateState) -> StudyMateState:
    model = build_chat_model()
    expected_points = default_expected_points("通用回答")
    local_grade = grade_answer(state["message"], expected_points)
    prompt = build_grade_prompt()
    chain = prompt | model.with_structured_output(GradeResult)
    result = chain.invoke(
        {
            "question": "请评价用户本轮技术回答",
            "expected_points": expected_points,
            "answer": state["message"],
        }
    )
    memory_repo = state.get("memory_repo")
    if memory_repo is not None:
        memory_repo.save_quiz_result(
            state["user_id"],
            "请评价用户本轮技术回答",
            state["message"],
            result.score,
            result.suggestion,
        )
    return {
        "answer": result.model_dump_json(ensure_ascii=False, indent=2),
        "memory_updated": result.keep_as_weakness,
        "traces": [
            {
                "tool_name": "grade_chain",
                "tool_input": {"answer": state["message"], "local_score_hint": local_grade.score},
                "tool_output": result.model_dump(),
            }
        ],
    }
