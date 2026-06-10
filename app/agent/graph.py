from collections.abc import Callable
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agent.prompts import build_grade_prompt, build_learn_prompt, build_plan_prompt, build_quiz_prompt, build_review_prompt
from app.agent.router import detect_intent
from app.agent.schemas import GradeResult, IntentType, QuizSet, ReviewResult, StudyPlan
from app.agent.state import StudyMateState
from app.agent.structured import invoke_structured_json
from app.llm.factory import build_chat_model
from app.memory.repository import MemoryRepository
from app.tools.memory import build_memory_context, format_memory_context, format_rag_context
from app.tools.plan import build_local_plan
from app.tools.quiz import default_expected_points, generate_quiz, grade_answer
from app.tools.review import extract_learning_signals


RagFactory = Callable[[], object]


def _build_route_node():
    def route_node(state: StudyMateState) -> StudyMateState:
        return {
            "intent": detect_intent(state["message"]),
            "memory_updated": False,
            "retrieved_chunks": [],
            "memory_context": {},
            "prompt_context": "",
            "rag_context": format_rag_context([]),
            "traces": [],
        }

    return route_node


def _build_retrieve_node(memory_repo: MemoryRepository, rag_service_factory: RagFactory | None):
    def retrieve_node(state: StudyMateState) -> StudyMateState:
        if rag_service_factory is None:
            chunks = []
        else:
            chunks = rag_service_factory().search(state["message"], top_k=5)

        memory_context = build_memory_context(
            memory_repo,
            state["user_id"],
            session_messages=state.get("session_messages", []),
        )
        prompt_context = format_memory_context(memory_context)
        rag_context = format_rag_context(chunks)
        return {
            "retrieved_chunks": chunks,
            "memory_context": memory_context,
            "prompt_context": prompt_context,
            "rag_context": rag_context,
            "traces": [
                {
                    "tool_name": "rag_retriever",
                    "tool_input": {"query": state["message"], "top_k": 5},
                    "tool_output": {"chunks": chunks},
                }
            ],
        }

    return retrieve_node


def _build_plan_node(memory_repo: MemoryRepository):
    def plan_node(state: StudyMateState) -> StudyMateState:
        model = build_chat_model()
        fallback_plan = build_local_plan(state["message"])
        plan = invoke_structured_json(
            model,
            build_plan_prompt(),
            StudyPlan,
            {
                "message": state["message"],
                "prompt_context": state.get("prompt_context", ""),
                "rag_context": state.get("rag_context", format_rag_context([])),
            },
        )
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

    return plan_node


def _build_review_node(memory_repo: MemoryRepository):
    def review_node(state: StudyMateState) -> StudyMateState:
        model = build_chat_model()
        signals = extract_learning_signals(state["message"])
        result = invoke_structured_json(
            model,
            build_review_prompt(),
            ReviewResult,
            {
                "message": state["message"],
                "signals": signals.model_dump_json(ensure_ascii=False),
                "prompt_context": state.get("prompt_context", ""),
                "rag_context": state.get("rag_context", format_rag_context([])),
            },
        )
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

    return review_node


def _build_learn_node(memory_repo: MemoryRepository):
    def learn_node(state: StudyMateState) -> StudyMateState:
        model = build_chat_model()
        chain = build_learn_prompt() | model | StrOutputParser()
        answer = chain.invoke(
            {
                "message": state["message"],
                "prompt_context": state.get("prompt_context", ""),
                "rag_context": state.get("rag_context", format_rag_context([])),
            }
        )
        return {"answer": answer, "memory_updated": False}

    return learn_node


def _build_quiz_node(memory_repo: MemoryRepository):
    def quiz_node(state: StudyMateState) -> StudyMateState:
        model = build_chat_model()
        long_term_memory = state.get("memory_context", {}).get("long_term_memory", {})
        weakness_items = long_term_memory.get("weaknesses", []) or []
        weaknesses = [item.get("topic", "") if isinstance(item, dict) else str(item) for item in weakness_items]
        weaknesses = [topic for topic in weaknesses if topic]
        fallback_questions = generate_quiz(weaknesses, count=5)
        quiz_set = invoke_structured_json(
            model,
            build_quiz_prompt(),
            QuizSet,
            {
                "weaknesses": weaknesses or ["RAG", "Agent", "Memory"],
                "prompt_context": state.get("prompt_context", ""),
                "rag_context": state.get("rag_context", format_rag_context([])),
            },
        )
        questions = quiz_set.questions
        answer = "\n".join(f"{question.id}. {question.question}\n参考要点：{'、'.join(question.expected_points)}" for question in questions)
        return {
            "answer": answer,
            "memory_updated": False,
            "traces": [
                {
                    "tool_name": "quiz_chain",
                    "tool_input": {
                        "weaknesses": weaknesses,
                        "fallback_question_hints": [question.model_dump() for question in fallback_questions],
                    },
                    "tool_output": {"questions": [question.model_dump() for question in questions]},
                }
            ],
        }

    return quiz_node


def _build_grade_node(memory_repo: MemoryRepository):
    def grade_node(state: StudyMateState) -> StudyMateState:
        model = build_chat_model()
        expected_points = default_expected_points("通用回答")
        local_grade = grade_answer(state["message"], expected_points)
        result = invoke_structured_json(
            model,
            build_grade_prompt(),
            GradeResult,
            {
                "question": "请评价用户本轮技术回答",
                "expected_points": expected_points,
                "answer": state["message"],
                "prompt_context": state.get("prompt_context", ""),
                "rag_context": state.get("rag_context", format_rag_context([])),
            },
        )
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

    return grade_node


def _pick_next(state: StudyMateState) -> Literal["make_plan", "retrieve", "review_record", "generate_quiz", "grade_answer"]:
    intent = state["intent"].value
    if intent == "learn_topic":
        return "retrieve"
    return intent  # type: ignore[return-value]


def build_studymate_graph(memory_repo: MemoryRepository, rag_service_factory: RagFactory | None = None):
    graph = StateGraph(StudyMateState)
    graph.add_node("route", _build_route_node())
    graph.add_node("retrieve", _build_retrieve_node(memory_repo, rag_service_factory))
    graph.add_node("make_plan", _build_plan_node(memory_repo))
    graph.add_node("learn_topic", _build_learn_node(memory_repo))
    graph.add_node("review_record", _build_review_node(memory_repo))
    graph.add_node("generate_quiz", _build_quiz_node(memory_repo))
    graph.add_node("grade_answer", _build_grade_node(memory_repo))

    graph.add_edge(START, "route")
    graph.add_edge("route", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        _pick_next,
        {
            "make_plan": "make_plan",
            "retrieve": "learn_topic",
            "review_record": "review_record",
            "generate_quiz": "generate_quiz",
            "grade_answer": "grade_answer",
        },
    )
    for node in ["make_plan", "learn_topic", "review_record", "generate_quiz", "grade_answer"]:
        graph.add_edge(node, END)

    return graph.compile(checkpointer=MemorySaver())
