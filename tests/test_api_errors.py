import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base, get_db
from app.judges.base import JudgeParseError
from app.main import app
from app.services.evaluation import EvaluationService


@pytest.fixture
def client(tmp_path):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    def override():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_evaluate_ok(client):
    r = client.post("/api/v1/evaluate", json={"input_text": "What is 2+2?", "output_text": "4"})
    assert r.status_code == 200 and 0 <= r.json()["hierarchy_score"] <= 10


def test_judge_failure_is_a_502_not_a_500(client, monkeypatch):
    async def boom(self, req, bypass_cache=False):
        raise JudgeParseError("bad reply")

    monkeypatch.setattr(EvaluationService, "evaluate", boom)
    r = client.post("/api/v1/evaluate", json={"input_text": "q", "output_text": "a"})
    assert r.status_code == 502 and "Judge failed" in r.json()["detail"]


def test_cors_is_not_wildcard(client):
    r = client.options(
        "/api/v1/health",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert r.headers.get("access-control-allow-origin") != "*"
    assert "evil.example" not in r.headers.get("access-control-allow-origin", "")
