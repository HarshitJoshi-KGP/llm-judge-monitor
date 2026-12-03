from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List, Optional

from app.db.session import get_db
from app.models.schemas import (
    EvaluationRequest,
    EvaluationResponse,
    BatchEvaluationRequest,
    CalibrationReport,
    DriftReport,
    HealthResponse,
    PromptVersionCreate,
    PromptVersionOut,
)
from app.services.evaluation import EvaluationService
from app.services.monitoring import MonitoringService
from app.db.models import PromptVersion
from app.core.config import get_settings

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)):
    settings = get_settings()
    try:
        from sqlalchemy import text
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version=settings.app_version,
        db_ok=db_ok,
        judges_available=["mock-balanced", "mock-strict-v1", "mock-lenient-v1", "openai (if key set)"],
    )


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(req: EvaluationRequest, db: Session = Depends(get_db)):
    svc = EvaluationService(db)
    return await svc.evaluate(req)


@router.post("/evaluate/batch")
async def evaluate_batch(req: BatchEvaluationRequest, db: Session = Depends(get_db)):
    svc = EvaluationService(db)
    results, batch_id = await svc.evaluate_batch(req.items, req.batch_id)
    return {"batch_id": batch_id, "count": len(results), "results": results}


@router.get("/calibration")
def calibration(
    batch_id: Optional[str] = None,
    use_hierarchy: bool = True,
    db: Session = Depends(get_db),
):
    svc = MonitoringService(db)
    return svc.get_calibration(batch_id=batch_id, use_hierarchy=use_hierarchy)


@router.post("/drift", response_model=DriftReport)
def drift(
    current_batch_id: str,
    reference_batch_id: str,
    use_hierarchy: bool = True,
    db: Session = Depends(get_db),
):
    svc = MonitoringService(db)
    report = svc.compute_drift(current_batch_id, reference_batch_id, use_hierarchy)
    return DriftReport(**report)


@router.get("/stats")
def stats(limit: int = 200, db: Session = Depends(get_db)):
    svc = MonitoringService(db)
    return svc.recent_stats(limit=limit)


@router.get("/batches")
def batches(db: Session = Depends(get_db)):
    svc = MonitoringService(db)
    return {"batches": svc.list_batches()}


@router.post("/prompts", response_model=PromptVersionOut)
def create_prompt(body: PromptVersionCreate, db: Session = Depends(get_db)):
    # deactivate previous with same name
    db.query(PromptVersion).filter(PromptVersion.name == body.name).update(
        {"is_active": False}
    )
    pv = PromptVersion(
        name=body.name,
        version=body.version,
        template=body.template,
        rubric=body.rubric,
        is_active=True,
    )
    db.add(pv)
    db.commit()
    db.refresh(pv)
    return pv


@router.get("/prompts", response_model=List[PromptVersionOut])
def list_prompts(db: Session = Depends(get_db)):
    return db.query(PromptVersion).order_by(PromptVersion.id.desc()).all()
