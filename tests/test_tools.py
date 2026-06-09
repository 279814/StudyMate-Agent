from app.tools.plan import default_focus_topics
from app.tools.quiz import default_expected_points
from app.tools.review import extract_learning_signals


def test_extract_learning_signals():
    signals = extract_learning_signals("我今天学了 RAG，但 MRR 还不太懂")
    assert "RAG" in signals.learned
    assert "MRR" in signals.weaknesses


def test_default_focus_topics():
    assert default_focus_topics("准备 AI 应用开发面试") == ["RAG", "Agent", "Function Calling", "Memory"]


def test_default_expected_points():
    points = default_expected_points("RRF")
    assert "按排名融合" in points
