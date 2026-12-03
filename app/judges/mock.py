"""Quality-aware mock judges for offline demo & testing.

These produce realistic, distinguishable score distributions so that
calibration and drift experiments are meaningful without external APIs.
"""

import hashlib
import random
import re
from typing import Optional
from app.judges.base import BaseJudge, JudgeResult


def _stable_seed(*parts: str) -> int:
    h = hashlib.md5("||".join(parts).encode()).hexdigest()
    return int(h[:8], 16)


# Simple correctness signals for common demo questions.
_CORRECT_SIGNALS = {
    "france": {"paris"},
    "capital of france": {"paris"},
    "photosynthesis": {"sunlight", "co2", "carbon dioxide", "glucose", "oxygen", "chlorophyll"},
    "hamlet": {"shakespeare"},
    "water cycle": {"evaporat", "precipitat", "condens", "cloud"},
    "2+2": {"4", "four"},
    "quantum entanglement": {"correlated", "entangled", "instant", "distance", "particle"},
    "japan": {"tokyo"},
    "capital of japan": {"tokyo"},
    "seasons": {"tilt", "axis", "orbit"},
    "programming languages": {"python", "javascript", "java", "rust", "c++", "go"},
    "gravity": {"force", "attract", "mass", "newton"},
    "machine learning": {"data", "pattern", "learn", "model", "algorithm"},
    "entropy": {"disorder", "uncertainty", "random"},
}


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9\s+]", " ", text.lower())


def _correctness_score(input_text: str, output_text: str) -> float:
    """Return a 0–1 correctness proxy based on expected keywords."""
    inp = _normalize(input_text)
    out = _normalize(output_text)

    matched_keys = 0
    total_keys = 0
    for key, signals in _CORRECT_SIGNALS.items():
        if key in inp:
            total_keys += 1
            if any(s in out for s in signals):
                matched_keys += 1

    if total_keys == 0:
        inp_tokens = set(inp.split())
        out_tokens = set(out.split())
        if not inp_tokens:
            return 0.4
        overlap = len(inp_tokens & out_tokens) / max(len(inp_tokens), 1)
        return min(0.7, 0.3 + overlap)

    return matched_keys / total_keys


def _length_penalty(output_text: str) -> float:
    n = len(output_text.strip())
    if n < 8:
        return -1.8
    if n < 20:
        return -0.6
    if n > 600:
        return -0.4
    return 0.0


class MockJudge(BaseJudge):
    """Single deterministic judge that can distinguish good vs bad answers."""

    def __init__(
        self,
        name: str = "mock-judge-v1",
        bias: float = 0.0,
        noise: float = 0.45,
        temperature: float = 0.0,
    ):
        super().__init__(name=name, temperature=temperature)
        self.bias = bias
        self.noise = noise

    async def score(
        self,
        input_text: str,
        output_text: str,
        prompt_template: str,
        rubric: Optional[str] = None,
    ) -> JudgeResult:
        seed = _stable_seed(self.name, input_text, output_text, prompt_template[:60])
        rng = random.Random(seed)

        corr = _correctness_score(input_text, output_text)
        base = 1.8 + corr * 7.2
        base += _length_penalty(output_text)
        base += self.bias

        noise = rng.gauss(0, self.noise)
        score = max(0.0, min(10.0, base + noise))

        if corr >= 0.8:
            explanation = "high factual alignment with expected answer"
        elif corr >= 0.4:
            explanation = "partial match; some key concepts present"
        else:
            explanation = "low factual alignment or incorrect content"

        if abs(noise) > 0.7:
            explanation += "; elevated internal uncertainty"

        return JudgeResult(
            model_name=self.name,
            score=round(score, 3),
            explanation=explanation,
            latency_ms=rng.uniform(35, 160),
        )


class StrictMockJudge(MockJudge):
    def __init__(self):
        super().__init__(name="mock-strict-v1", bias=-0.85, noise=0.4)


class LenientMockJudge(MockJudge):
    def __init__(self):
        super().__init__(name="mock-lenient-v1", bias=0.7, noise=0.35)
