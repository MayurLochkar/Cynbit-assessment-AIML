from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_qualify_ai_agent_lead():
    payload = {
        "name": "Aarav",
        "company": "FinScale",
        "source": "Referral",
        "message": "We need an autonomous AI voice agent and LLM automation ASAP. Budget $20k.",
    }
    resp = client.post("/v1/qualify", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["priority_tier"] == "Hot (P0)"
    assert data["primary_match"]["assigned_pod"] == "AI Engineering Pod"
    assert data["signals"]["budget_tier"] == "Enterprise ($15k+)"
    assert data["signals"]["urgency"] == "Immediate"


def test_qualify_seo_lead():
    payload = {
        "name": "Rohan",
        "company": "EduSpark",
        "source": "Performance Ad",
        "message": "Need technical seo and google ads funnel optimization next month.",
    }
    resp = client.post("/v1/qualify", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["primary_match"]["assigned_pod"] == "Growth & Technical SEO Pod"
