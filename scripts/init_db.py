#!/usr/bin/env python3
"""Create tables and default prompt version."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db.session import engine, Base, SessionLocal
from app.db.models import PromptVersion
from app.services.evaluation import DEFAULT_TEMPLATE

def main():
    print("Creating tables...")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    existing = db.query(PromptVersion).filter(PromptVersion.name == "default").first()
    if not existing:
        pv = PromptVersion(
            name="default",
            version="1.0",
            template=DEFAULT_TEMPLATE,
            rubric="Correctness, Relevance, Completeness, Clarity (equal weight)",
            is_active=True,
        )
        db.add(pv)
        db.commit()
        print("Created default prompt version.")
    else:
        print("Default prompt already exists.")
    db.close()
    print("Done.")

if __name__ == "__main__":
    main()
