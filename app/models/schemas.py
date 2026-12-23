from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


class PromptVersionCreate(BaseModel):
    name: str
    version: str
    template: str
    rubric: Optional[str] = None


class PromptVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    version: str
    template: str
    rubric: Optional[str]
    is_active: bool
    created_at: datetime


class EvaluationRequest(BaseModel):
    input_text: str = Field(..., min_length=1)
    output_text: str = Field(..., min_length=1)
    task_type: str = "general"
    prompt_version: Optional[str] = None  # name of version
    use_hierarchy: bool = True
    batch_id: Optional[str] = None
    human_score: Optional[float] = Field(None, ge=0, le=10)
    human_rater: Optional[str] = None


class JudgeScore(BaseModel):
    model_name: str
    score: float
    explanation: Optional[str] = None
    latency_ms: float = 0.0


class EvaluationResponse(BaseModel):
    request_id: str
    single_score: Optional[float]
    hierarchy_score: Optional[float]
    judge_scores: List[JudgeScore]
    confidence: float
    explanation: Optional[str]
    latency_ms: float
    cost_usd: float
    cached: bool
    prompt_version: str
    created_at: datetime


class BatchEvaluationRequest(BaseModel):
    items: List[EvaluationRequest]
    batch_id: Optional[str] = None


class CalibrationReport(BaseModel):
    n_samples: int
    spearman: Optional[float]
    pearson: Optional[float]
    ece: Optional[float]
    brier: Optional[float]
    mean_abs_error: Optional[float]
    details: Dict[str, Any] = {}


class DriftReport(BaseModel):
    batch_id: str
    reference_batch_id: str
    psi: float
    kl_divergence: float
    mean_score_shift: float
    p_value: float = 1.0
    significant_drift: bool
    insufficient_data: bool = False
    n_samples: int
    recommendation: str


class HealthResponse(BaseModel):
    status: str
    version: str
    db_ok: bool
    judges_available: List[str]
