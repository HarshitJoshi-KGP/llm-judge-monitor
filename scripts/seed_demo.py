#!/usr/bin/env python3
"""Seed realistic demo evaluations with human labels for calibration & drift demos.

- bypass_cache=True so every row is written.
- Batch 1 (ref): hierarchy, clean human labels
- Batch 2 (prod): hierarchy, mild human-label noise (same model scores → low drift)
- Batch 3 (drifted): single strict judge → different score distribution → visible PSI/KL
"""

import sys
import asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.session import SessionLocal, engine, Base
from app.judges.mock import StrictMockJudge
from app.services.evaluation import EvaluationService
from app.models.schemas import EvaluationRequest
import random

SAMPLES = [
    ("What is the capital of France?", "Paris is the capital of France.", 9.5),
    ("Explain photosynthesis briefly.", "Plants convert sunlight, water and CO2 into glucose and oxygen.", 8.5),
    ("Who wrote Hamlet?", "William Shakespeare wrote Hamlet.", 9.0),
    ("Summarize the water cycle.", "Water evaporates, forms clouds, precipitates, and returns to earth.", 8.0),
    ("What is 2+2?", "The answer is 4.", 10.0),
    ("Describe quantum entanglement.", "Two particles can be correlated such that measuring one instantly affects the other, regardless of distance.", 7.5),
    ("Capital of Japan?", "Tokyo.", 9.0),
    ("What causes seasons?", "The tilt of Earth's axis relative to its orbit around the sun.", 8.5),
    ("Name three programming languages.", "Python, JavaScript, and Rust.", 9.0),
    ("Explain gravity in one sentence.", "Gravity is the force that attracts two bodies toward each other proportional to their masses.", 8.0),
    # Lower quality examples
    ("What is the capital of France?", "I think it might be Lyon or something.", 3.0),
    ("Explain photosynthesis.", "It's when plants do stuff with light.", 2.5),
    ("Who wrote Hamlet?", "Some English guy a long time ago.", 4.0),
    ("What is 2+2?", "Maybe 5?", 1.5),
    ("Capital of Japan?", "Kyoto is the capital.", 2.0),
]


async def seed_batch(db, batch_id: str, samples, human_noise: float = 0.0, use_hierarchy: bool = True, single_judge=None):
    svc = EvaluationService(db, single_judge=single_judge)
    for inp, out, human in samples:
        h = max(0.0, min(10.0, human + random.gauss(0, human_noise)))
        req = EvaluationRequest(
            input_text=inp,
            output_text=out,
            task_type="qa",
            use_hierarchy=use_hierarchy,
            batch_id=batch_id,
            human_score=round(h, 1),
            human_rater="demo-rater",
        )
        await svc.evaluate(req, bypass_cache=True)
    print(f"Seeded batch '{batch_id}' with {len(samples)} items (hierarchy={use_hierarchy}).")


async def main():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    random.seed(42)

    # Reference: hierarchy + clean labels
    await seed_batch(db, "ref-2024-q4", SAMPLES, human_noise=0.0, use_hierarchy=True)

    # Same judge config, mild label noise → scores almost identical → low drift
    await seed_batch(db, "prod-2025-01", SAMPLES, human_noise=0.4, use_hierarchy=True)

    # Different judge config (single strict) → shifted score distribution → clear drift
    await seed_batch(
        db, "strict-judge-run", SAMPLES, human_noise=0.0, use_hierarchy=False, single_judge=StrictMockJudge()
    )

    # Extra unlabeled traffic on prod batch
    extra = [
        ("What is machine learning?", "ML is a subset of AI that learns patterns from data."),
        ("Define entropy.", "A measure of disorder or uncertainty in a system."),
    ]
    svc = EvaluationService(db)
    for inp, out in extra:
        await svc.evaluate(
            EvaluationRequest(
                input_text=inp,
                output_text=out,
                batch_id="prod-2025-01",
                use_hierarchy=True,
            ),
            bypass_cache=True,
        )
    print("Seeded extra unlabeled items on prod-2025-01.")
    db.close()
    print("Demo data ready.")
    print("  Calibration: use ref-2024-q4 or prod-2025-01")
    print("  Drift: compare ref-2024-q4 vs strict-judge-run (should show significant shift)")


if __name__ == "__main__":
    asyncio.run(main())
