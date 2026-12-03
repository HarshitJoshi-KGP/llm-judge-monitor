from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import time
import hashlib
import json


class JudgeError(RuntimeError):
    """A judge could not produce a score (config, transport or parse failure)."""


class JudgeConfigError(JudgeError):
    pass


class JudgeParseError(JudgeError):
    pass


@dataclass
class JudgeResult:
    model_name: str
    score: float  # 0-10 scale
    explanation: str = ""
    latency_ms: float = 0.0
    raw_response: Optional[str] = None
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class BaseJudge(ABC):
    def __init__(self, name: str, temperature: float = 0.0):
        self.name = name
        self.temperature = temperature

    @abstractmethod
    async def score(
        self,
        input_text: str,
        output_text: str,
        prompt_template: str,
        rubric: Optional[str] = None,
    ) -> JudgeResult:
        ...

    def _hash_key(self, input_text: str, output_text: str, prompt: str) -> str:
        payload = json.dumps(
            {"in": input_text, "out": output_text, "p": prompt, "j": self.name},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:32]
