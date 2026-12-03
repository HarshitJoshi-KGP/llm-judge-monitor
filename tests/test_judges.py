import asyncio
import pytest
from app.judges.mock import MockJudge, StrictMockJudge, LenientMockJudge
from app.judges.hierarchy import HierarchyJudge


def test_mock_judge_stable():
    j = MockJudge(name="test")
    r1 = asyncio.run(
        j.score("q", "a good answer that is long enough", "template {input} {output}")
    )
    r2 = asyncio.run(
        j.score("q", "a good answer that is long enough", "template {input} {output}")
    )
    assert r1.score == r2.score
    assert 0 <= r1.score <= 10


def test_mock_distinguishes_quality():
    j = MockJudge(name="quality-test", noise=0.15)
    good = asyncio.run(
        j.score(
            "What is the capital of France?",
            "Paris is the capital of France.",
            "Score the output for the input.",
        )
    )
    bad = asyncio.run(
        j.score(
            "What is the capital of France?",
            "Maybe 5?",
            "Score the output for the input.",
        )
    )
    assert good.score > bad.score + 1.5, f"good={good.score}, bad={bad.score}"


def test_hierarchy():
    judges = [MockJudge(), StrictMockJudge(), LenientMockJudge()]
    h = HierarchyJudge(judges, aggregation="mean")
    agg, results, conf = asyncio.run(
        h.score("input", "output text", "prompt {input} {output}")
    )
    assert len(results) == 3
    assert 0 <= agg <= 10
    assert 0 <= conf <= 1
