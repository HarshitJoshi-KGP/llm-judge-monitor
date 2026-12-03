from app.core.time import utcnow
from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime, Boolean, JSON, ForeignKey, Index
)
from sqlalchemy.orm import relationship
from app.db.session import Base


class PromptVersion(Base):
    __tablename__ = "prompt_versions"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), unique=True, nullable=False)
    version = Column(String(32), nullable=False)
    template = Column(Text, nullable=False)
    rubric = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow)
    is_active = Column(Boolean, default=True)

    evaluations = relationship("Evaluation", back_populates="prompt_version")


class Evaluation(Base):
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(64), unique=True, index=True)
    input_text = Column(Text, nullable=False)
    output_text = Column(Text, nullable=False)
    task_type = Column(String(64), default="general")  # summary, qa, etc.

    # Judge results
    single_score = Column(Float, nullable=True)
    hierarchy_score = Column(Float, nullable=True)
    judge_scores = Column(JSON, nullable=True)  # list of individual scores
    confidence = Column(Float, nullable=True)  # 1 - disagreement
    explanation = Column(Text, nullable=True)

    # Meta
    prompt_version_id = Column(Integer, ForeignKey("prompt_versions.id"))
    judge_config = Column(JSON, nullable=True)
    latency_ms = Column(Float, nullable=True)
    cost_usd = Column(Float, nullable=True)
    cached = Column(Boolean, default=False)

    # Human label (for calibration)
    human_score = Column(Float, nullable=True)
    human_rater = Column(String(64), nullable=True)

    batch_id = Column(String(64), index=True, nullable=True)
    created_at = Column(DateTime, default=utcnow, index=True)

    prompt_version = relationship("PromptVersion", back_populates="evaluations")

    __table_args__ = (
        Index("ix_eval_batch_created", "batch_id", "created_at"),
    )


class DriftSnapshot(Base):
    __tablename__ = "drift_snapshots"

    id = Column(Integer, primary_key=True)
    batch_id = Column(String(64), index=True)
    reference_batch_id = Column(String(64))
    psi = Column(Float)
    kl_divergence = Column(Float)
    mean_score_shift = Column(Float)
    n_samples = Column(Integer)
    created_at = Column(DateTime, default=utcnow)
    details = Column(JSON, nullable=True)


class CacheEntry(Base):
    __tablename__ = "cache_entries"

    id = Column(Integer, primary_key=True)
    cache_key = Column(String(128), unique=True, index=True)
    result_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow)
    hits = Column(Integer, default=0)
