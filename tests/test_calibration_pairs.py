from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Evaluation
from app.db.session import Base
from app.services.monitoring import MonitoringService


def test_scores_stay_with_their_own_labels_when_modes_are_mixed():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    for i in range(12):
        hierarchy = i % 3 != 0  # every third row was scored by a single judge only
        db.add(Evaluation(input_text="q", output_text="a", human_score=float(i),
                          hierarchy_score=float(i) if hierarchy else None, single_score=float(i)))
    db.commit()
    report = MonitoringService(db).get_calibration(use_hierarchy=True)
    assert report["n_samples"] == 8
    assert report["mae"] == 0
