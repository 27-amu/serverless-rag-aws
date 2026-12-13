"""End-to-end test of the API in local mode with the deterministic fake provider."""
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SAMPLES = Path(__file__).resolve().parents[1] / "sample_docs"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("ANALYTICS_BACKEND", "local")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MIN_SCORE", "0.2")

    from app import api
    from app.ingest import ingest_all

    api.deps.cache_clear()
    shutil.copytree(SAMPLES, tmp_path / "docs")
    ingest_all()
    yield TestClient(api.app)
    api.deps.cache_clear()


def test_health_and_documents(client):
    assert client.get("/health").json()["chunks_indexed"] > 0
    docs = {d["document"] for d in client.get("/documents").json()["documents"]}
    assert docs == {"leave_policy.md", "expense_policy.md", "cloud_onboarding.md"}


def test_ask_returns_grounded_sources(client):
    r = client.post("/ask", json={"question": "How many days of sick leave do employees get?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answered"] is True
    assert body["sources"][0]["document"] == "leave_policy.md"


def test_unanswerable_question_is_logged_as_content_gap(client):
    r = client.post("/ask", json={"question": "zebra quantum pizza?"})
    assert r.json()["answered"] is False
    gaps = client.get("/analytics/unanswered").json()["questions"]
    assert gaps[0]["question"] == "zebra quantum pizza?"
    summary = client.get("/analytics/summary").json()
    assert summary["total_queries"] == 1
    assert summary["retrieval"]["unanswered_rate"] == 1.0


def test_lambda_handler_with_api_gateway_event(client):
    """The Mangum adapter translates an API Gateway HTTP API (v2) event into a FastAPI request."""
    from app.api import handler

    event = {
        "version": "2.0", "routeKey": "$default", "rawPath": "/health", "rawQueryString": "",
        "headers": {"host": "example.execute-api.us-east-1.amazonaws.com"},
        "requestContext": {"http": {"method": "GET", "path": "/health", "sourceIp": "1.2.3.4",
                                    "protocol": "HTTP/1.1"}, "stage": "$default"},
        "isBase64Encoded": False,
    }
    resp = handler(event, type("Ctx", (), {})())
    assert resp["statusCode"] == 200 and "chunks_indexed" in resp["body"]
