import uuid
import json
import hashlib
import asyncio
from app.core.time import utcnow
from typing import Optional, List
from sqlalchemy.orm import Session

from app.db.models import Evaluation, PromptVersion, CacheEntry
from app.judges import MockJudge, StrictMockJudge, LenientMockJudge, HierarchyJudge, OpenAIJudge
from app.core.config import get_settings
from app.models.schemas import EvaluationRequest, EvaluationResponse, JudgeScore


DEFAULT_TEMPLATE = """Evaluate the quality of the following OUTPUT given the INPUT.

INPUT:
{input}

OUTPUT:
{output}

Score from 0 (completely useless) to 10 (excellent). Consider correctness, relevance, completeness and clarity.
"""


class EvaluationService:
    def __init__(self, db: Session, single_judge=None):
        self.db = db
        self.settings = get_settings()

        # Default hierarchy of three mock judges with different biases
        self.default_judges = [
            MockJudge(name="mock-balanced"),
            StrictMockJudge(),
            LenientMockJudge(),
        ]
        self.hierarchy = HierarchyJudge(self.default_judges, aggregation="mean")
        self.single = single_judge or self.default_judges[0]

        # Real LLM judge (used when API key is present)
        self.openai_judge = None
        if self.settings.openai_api_key:
            self.openai_judge = OpenAIJudge(
                name="openai-primary",
                model=self.settings.default_judge_model,
                temperature=self.settings.judge_temperature,
            )
        # Optional real multi-model hierarchy (HIERARCHY_MODELS=m1,m2,m3)
        self.real_hierarchy = None
        models = self.settings.hierarchy_model_list
        if self.settings.openai_api_key and len(models) >= 2:
            self.real_hierarchy = HierarchyJudge(
                [
                    OpenAIJudge(name=m, model=m, temperature=self.settings.judge_temperature)
                    for m in models
                ],
                aggregation="mean",
            )

    def _get_prompt(self, name: Optional[str] = None) -> PromptVersion:
        q = self.db.query(PromptVersion)
        if name:
            pv = q.filter(PromptVersion.name == name, PromptVersion.is_active == True).first()
            if pv:
                return pv
        pv = q.filter(PromptVersion.is_active == True).order_by(PromptVersion.id.desc()).first()
        if pv:
            return pv
        pv = PromptVersion(
            name="default",
            version="1.0",
            template=DEFAULT_TEMPLATE,
            rubric="Correctness, Relevance, Completeness, Clarity (equal weight)",
        )
        self.db.add(pv)
        self.db.commit()
        self.db.refresh(pv)
        return pv

    def _cache_key(self, req: EvaluationRequest, prompt_name: str, prompt_version: str) -> str:
        payload = (
            f"{req.input_text}||{req.output_text}||{prompt_name}||{prompt_version}"
            f"||{req.use_hierarchy}||{bool(self.openai_judge)}||{self.single.name}"
            f"||{self.settings.default_judge_model}||{self.settings.hierarchy_models}"
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:40]

    async def evaluate(self, req: EvaluationRequest, bypass_cache: bool = False) -> EvaluationResponse:
        prompt = self._get_prompt(req.prompt_version)
        cache_key = self._cache_key(req, prompt.name, prompt.version)

        # Cache lookup (still persist a new Evaluation row so batches stay complete)
        cached_payload = None
        if self.settings.enable_cache and not bypass_cache:
            entry = self.db.query(CacheEntry).filter(CacheEntry.cache_key == cache_key).first()
            if entry:
                entry.hits += 1
                self.db.commit()
                cached_payload = json.loads(entry.result_json)

        request_id = str(uuid.uuid4())

        if cached_payload is not None:
            # Re-use scores but always write a fresh Evaluation row
            single_score = cached_payload.get("single_score")
            hierarchy_score = cached_payload.get("hierarchy_score")
            confidence = cached_payload.get("confidence", 1.0)
            explanation = cached_payload.get("explanation")
            judge_scores_data = cached_payload.get("judge_scores", [])
            latency_ms = cached_payload.get("latency_ms", 0.0)
            cost_usd = cached_payload.get("cost_usd", 0.0)
            cached = True
            judge_scores = [JudgeScore(**j) for j in judge_scores_data]
        else:
            cached = False
            # Prefer real LLM judge when available
            if self.openai_judge is not None and not req.use_hierarchy:
                r = await self.openai_judge.score(
                    req.input_text, req.output_text, prompt.template, prompt.rubric
                )
                results = [r]
                single_score = r.score
                hierarchy_score = None
                confidence = 1.0
            elif self.real_hierarchy is not None and req.use_hierarchy:
                agg, results, confidence = await self.real_hierarchy.score(
                    req.input_text, req.output_text, prompt.template, prompt.rubric
                )
                single_score = results[0].score
                hierarchy_score = agg
            elif self.openai_judge is not None and req.use_hierarchy:
                # One real model + two mock judges (a demo mix, not a research hierarchy;
                # set HIERARCHY_MODELS for a real multi-model hierarchy)
                mixed = HierarchyJudge(
                    [self.openai_judge, self.default_judges[1], self.default_judges[2]],
                    aggregation="mean",
                )
                agg, results, confidence = await mixed.score(
                    req.input_text, req.output_text, prompt.template, prompt.rubric
                )
                single_score = results[0].score
                hierarchy_score = agg
            else:
                if req.use_hierarchy:
                    agg, results, confidence = await self.hierarchy.score(
                        req.input_text, req.output_text, prompt.template, prompt.rubric
                    )
                    single_score = results[0].score if results else None
                    hierarchy_score = agg
                else:
                    r = await self.single.score(
                        req.input_text, req.output_text, prompt.template, prompt.rubric
                    )
                    results = [r]
                    single_score = r.score
                    hierarchy_score = None
                    confidence = 1.0

            latency_ms = sum(r.latency_ms for r in results)
            cost_usd = sum(r.cost_usd for r in results)

            judge_scores = [
                JudgeScore(
                    model_name=r.model_name,
                    score=r.score,
                    explanation=r.explanation,
                    latency_ms=r.latency_ms,
                )
                for r in results
            ]
            explanation = "; ".join(r.explanation for r in results if r.explanation)[:500]

        # Always persist
        eval_row = Evaluation(
            request_id=request_id,
            input_text=req.input_text,
            output_text=req.output_text,
            task_type=req.task_type,
            single_score=single_score,
            hierarchy_score=hierarchy_score,
            judge_scores=[{"model": j.model_name, "score": j.score} for j in judge_scores],
            confidence=confidence,
            explanation=explanation,
            prompt_version_id=prompt.id,
            judge_config={
                "use_hierarchy": req.use_hierarchy,
                "n_judges": len(judge_scores),
                "openai_used": self.openai_judge is not None,
            },
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            cached=cached,
            human_score=req.human_score,
            human_rater=req.human_rater,
            batch_id=req.batch_id,
        )
        self.db.add(eval_row)
        self.db.commit()

        resp = EvaluationResponse(
            request_id=request_id,
            single_score=single_score,
            hierarchy_score=hierarchy_score,
            judge_scores=judge_scores,
            confidence=confidence,
            explanation=explanation,
            latency_ms=round(latency_ms, 1),
            cost_usd=cost_usd,
            cached=cached,
            prompt_version=f"{prompt.name}@v{prompt.version}",
            created_at=utcnow(),
        )

        # Store in cache only on first computation and when not bypassing
        if not cached and not bypass_cache and self.settings.enable_cache:
            # Guard against race / duplicate keys
            existing = self.db.query(CacheEntry).filter(CacheEntry.cache_key == cache_key).first()
            if existing is None:
                cache = CacheEntry(
                    cache_key=cache_key,
                    result_json=resp.model_dump_json(),
                )
                self.db.add(cache)
                self.db.commit()

        return resp

    async def evaluate_batch(
        self, items: List[EvaluationRequest], batch_id: Optional[str] = None, bypass_cache: bool = False
    ):
        results = []
        bid = batch_id or str(uuid.uuid4())[:8]
        for item in items:
            item.batch_id = bid
            results.append(await self.evaluate(item, bypass_cache=bypass_cache))
        return results, bid
