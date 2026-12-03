"""OpenAI-compatible judge (OpenAI, Groq, Together, vLLM, ...).

Failure policy: this judge never invents a score. Missing key, exhausted retries
or an unparseable reply raise a JudgeError so callers can count / surface failures.
"""

import json
import re
import time
from typing import Optional

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings
from app.judges.base import BaseJudge, JudgeConfigError, JudgeParseError, JudgeResult

_SYSTEM = (
    "You are an expert evaluator. Score the given OUTPUT for the INPUT on a 0-10 scale. "
    'Respond with a JSON object only: {"score": <float>, "explanation": "<short reason>"}.'
)


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or code >= 500
    return False


def parse_judge_reply(content: str) -> tuple[float, str]:
    """Extract (score, explanation) from a model reply. Raises JudgeParseError."""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if "score" in obj:
                return _clamp(float(obj["score"])), str(obj.get("explanation", ""))
        except (ValueError, TypeError):
            pass
    # Fallback: an explicit "score: 7.5" / "Score = 8/10" pattern only (never "first number")
    m = re.search(r"score\W{0,4}(\d+(?:\.\d+)?)", content, re.IGNORECASE)
    if m:
        return _clamp(float(m.group(1))), content[:200]
    raise JudgeParseError(f"Could not parse a score from judge reply: {content[:120]!r}")


def _clamp(x: float) -> float:
    return max(0.0, min(10.0, x))


class OpenAIJudge(BaseJudge):
    def __init__(
        self,
        name: str = "openai-judge",
        model: Optional[str] = None,
        temperature: float = 0.0,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,  # injectable for tests
    ):
        settings = get_settings()
        super().__init__(name=name, temperature=temperature)
        self.settings = settings
        self.model = model or settings.default_judge_model
        self.api_key = api_key or settings.openai_api_key
        self.base_url = (base_url or settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        self.transport = transport

    async def _post(self, payload: dict) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_retryable),
            stop=stop_after_attempt(self.settings.judge_max_retries + 1),
            wait=wait_exponential(multiplier=0.5, max=8),
            reraise=True,
        ):
            with attempt:
                async with httpx.AsyncClient(
                    timeout=self.settings.judge_timeout_seconds, transport=self.transport
                ) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions", headers=headers, json=payload
                    )
                    resp.raise_for_status()
                    return resp.json()
        raise RuntimeError("unreachable")  # pragma: no cover

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        s = self.settings
        return (
            prompt_tokens * s.judge_input_cost_per_1m + completion_tokens * s.judge_output_cost_per_1m
        ) / 1_000_000

    async def score(
        self,
        input_text: str,
        output_text: str,
        prompt_template: str,
        rubric: Optional[str] = None,
    ) -> JudgeResult:
        if not self.api_key:
            raise JudgeConfigError(
                "OpenAIJudge needs OPENAI_API_KEY (or api_key=...). "
                "It does not fall back to the mock judge."
            )

        system = _SYSTEM + (f"\n\nRubric:\n{rubric}" if rubric else "")
        # str.replace, not str.format: user text / rubric may contain braces
        user = prompt_template.replace("{input}", input_text).replace("{output}", output_text)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.settings.judge_max_tokens,
        }

        t0 = time.perf_counter()
        data = await self._post(payload)
        latency = (time.perf_counter() - t0) * 1000

        content = data["choices"][0]["message"]["content"] or ""
        score, explanation = parse_judge_reply(content)
        usage = data.get("usage") or {}
        pt, ct = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

        return JudgeResult(
            model_name=self.name,
            score=score,
            explanation=explanation,
            latency_ms=latency,
            raw_response=content,
            cost_usd=self._cost(pt, ct),
            prompt_tokens=pt,
            completion_tokens=ct,
        )
