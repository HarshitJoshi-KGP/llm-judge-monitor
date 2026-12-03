"""Hierarchy-of-models judge: multiple independent judges + aggregation."""

from typing import List, Optional, Literal
import asyncio
import statistics
from app.judges.base import BaseJudge, JudgeResult


Aggregation = Literal["mean", "median", "majority", "weighted"]


class HierarchyJudge:
    def __init__(
        self,
        judges: List[BaseJudge],
        aggregation: Aggregation = "mean",
        weights: Optional[List[float]] = None,
    ):
        if not judges:
            raise ValueError("At least one judge required")
        self.judges = judges
        self.aggregation = aggregation
        self.weights = weights or [1.0] * len(judges)
        if len(self.weights) != len(judges):
            raise ValueError("weights length must match number of judges")

    async def score(
        self,
        input_text: str,
        output_text: str,
        prompt_template: str,
        rubric: Optional[str] = None,
    ) -> tuple[float, List[JudgeResult], float]:
        """
        Returns (aggregated_score, individual_results, confidence)
        confidence = 1 - normalized_std (higher = more agreement)
        """
        # Run judges concurrently
        tasks = [
            j.score(input_text, output_text, prompt_template, rubric)
            for j in self.judges
        ]
        results: List[JudgeResult] = await asyncio.gather(*tasks)

        scores = [r.score for r in results]

        if self.aggregation == "mean":
            agg = statistics.mean(scores)
        elif self.aggregation == "median":
            agg = statistics.median(scores)
        elif self.aggregation == "majority":
            binned = [round(s * 2) / 2 for s in scores]
            agg = statistics.mode(binned)
        elif self.aggregation == "weighted":
            total_w = sum(self.weights)
            agg = sum(s * w for s, w in zip(scores, self.weights)) / total_w
        else:
            agg = statistics.mean(scores)

        if len(scores) == 1:
            confidence = 1.0
        else:
            std = statistics.stdev(scores)
            confidence = max(0.0, 1.0 - (std / 2.5))

        return round(agg, 3), list(results), round(confidence, 3)
