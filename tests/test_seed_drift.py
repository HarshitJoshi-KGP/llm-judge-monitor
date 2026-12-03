"""End-to-end: seed the three demo batches and check calibration + drift behave."""
import asyncio
import importlib.util
import random
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Evaluation
from app.db.session import Base
from app.judges.mock import StrictMockJudge
from app.services.monitoring import MonitoringService

SEED = Path(__file__).resolve().parents[1] / "scripts" / "seed_demo.py"


def _load_seed():
    spec = importlib.util.spec_from_file_location("seed_demo", SEED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seeded_db(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path/'t.db'}")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()
    seed = _load_seed()
    random.seed(42)

    async def run():
        await seed.seed_batch(db, "ref", seed.SAMPLES, use_hierarchy=True)
        await seed.seed_batch(db, "same", seed.SAMPLES, human_noise=0.4, use_hierarchy=True)
        await seed.seed_batch(
            db, "strict", seed.SAMPLES, use_hierarchy=False, single_judge=StrictMockJudge()
        )

    asyncio.run(run())
    return db, len(seed.SAMPLES)


def test_every_batch_is_fully_persisted(tmp_path):
    db, n = _seeded_db(tmp_path)
    for b in ("ref", "same", "strict"):
        assert db.query(Evaluation).filter(Evaluation.batch_id == b).count() == n


def test_calibration_is_positive(tmp_path):
    db, n = _seeded_db(tmp_path)
    rep = MonitoringService(db).get_calibration("ref")
    assert rep["n_samples"] == n and rep["spearman"] > 0.5


def test_same_config_shows_no_drift_and_strict_judge_does(tmp_path):
    db, _ = _seeded_db(tmp_path)
    m = MonitoringService(db)
    same = m.compute_drift("same", "ref")
    strict = m.compute_drift("strict", "ref")
    assert not same["significant_drift"]
    assert strict["n_samples"] > 0 and strict["significant_drift"]
    assert strict["mean_score_shift"] < -0.5


def test_empty_batch_reports_insufficient_data(tmp_path):
    db, _ = _seeded_db(tmp_path)
    rep = MonitoringService(db).compute_drift("does-not-exist", "ref")
    assert rep["insufficient_data"] and not rep["significant_drift"]
