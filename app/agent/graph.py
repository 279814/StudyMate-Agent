from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import grade_node, learn_node, plan_node, quiz_node, retrieve_node, review_node, route_node
from app.agent.state import StudyMateState


def _pick_next(state: StudyMateState) -> Literal["make_plan", "retrieve", "review_record", "generate_quiz", "grade_answer"]:
    intent = state["intent"].value
    if intent == "learn_topic":
        return "retrieve"
    return intent  # type: ignore[return-value]


def build_studymate_graph():
    graph = StateGraph(StudyMateState)
    graph.add_node("route", route_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("make_plan", plan_node)
    graph.add_node("learn_topic", learn_node)
    graph.add_node("review_record", review_node)
    graph.add_node("generate_quiz", quiz_node)
    graph.add_node("grade_answer", grade_node)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        _pick_next,
        {
            "make_plan": "make_plan",
            "retrieve": "retrieve",
            "review_record": "review_record",
            "generate_quiz": "generate_quiz",
            "grade_answer": "grade_answer",
        },
    )
    graph.add_edge("retrieve", "learn_topic")
    for node in ["make_plan", "learn_topic", "review_record", "generate_quiz", "grade_answer"]:
        graph.add_edge(node, END)

    return graph.compile(checkpointer=MemorySaver())
