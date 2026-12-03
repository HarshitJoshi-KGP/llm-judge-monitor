import asyncio
import json

import httpx
import pytest

from app.core.config import get_settings
from app.judges.base import JudgeConfigError, JudgeParseError
from app.judges.openai_judge import OpenAIJudge, parse_judge_reply


def _reply(content: str, usage=None):
    body = {"choices": [{"message": {"content": content}}]}
    if usage:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _judge(handler, **kw):
    return OpenAIJudge(
        name="t", model="m", api_key="k", base_url="http://x/v1",
        transport=httpx.MockTransport(handler), **kw,
    )


def run(coro):
    return asyncio.run(coro)


def test_parses_json_and_tracks_tokens_and_cost(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "judge_input_cost_per_1m", 1.0)
    monkeypatch.setattr(s, "judge_output_cost_per_1m", 2.0)
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return _reply('```json\n{"score": 7.5, "explanation": "ok"}\n```',
                      {"prompt_tokens": 1000, "completion_tokens": 500})

    r = run(_judge(handler).score("What is {x}?", "braces {y} are fine", "I:{input}\nO:{output}"))
    assert r.score == 7.5 and r.explanation == "ok"
    assert (r.prompt_tokens, r.completion_tokens) == (1000, 500)
    assert r.cost_usd == pytest.approx(0.002)
    # user text containing braces must not break templating
    assert "What is {x}?" in seen["body"]["messages"][1]["content"]
    assert seen["body"]["max_tokens"] == s.judge_max_tokens


def test_scores_are_clamped():
    r = run(_judge(lambda req: _reply('{"score": 42}')).score("q", "a", "{input}{output}"))
    assert r.score == 10.0


def test_missing_key_raises_instead_of_faking_a_score():
    j = OpenAIJudge(name="t", model="m", api_key=None, base_url="http://x/v1")
    j.api_key = None
    with pytest.raises(JudgeConfigError):
        run(j.score("q", "a", "{input}{output}"))


def test_unparseable_reply_raises_not_5():
    with pytest.raises(JudgeParseError):
        run(_judge(lambda req: _reply("I refuse to score this.")).score("q", "a", "{input}{output}"))


def test_parse_ignores_stray_numbers():
    with pytest.raises(JudgeParseError):
        parse_judge_reply("Answer 2 of 3 looks plausible")
    assert parse_judge_reply("Score: 8/10, solid")[0] == 8.0


def test_retries_on_429_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(429) if calls["n"] < 3 else _reply('{"score": 6}')

    r = run(_judge(handler).score("q", "a", "{input}{output}"))
    assert r.score == 6.0 and calls["n"] == 3


def test_does_not_retry_on_401(monkeypatch):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(401)

    with pytest.raises(httpx.HTTPStatusError):
        run(_judge(handler).score("q", "a", "{input}{output}"))
    assert calls["n"] == 1


def test_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(get_settings(), "judge_max_retries", 1)
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503)

    with pytest.raises(httpx.HTTPStatusError):
        run(_judge(handler).score("q", "a", "{input}{output}"))
    assert calls["n"] == 2  # 1 try + 1 retry
