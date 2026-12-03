"""
Cynbit LeadPulse AI — FastAPI Microservice.
Run: uvicorn app.main:app --reload
"""

from fastapi import FastAPI
from app.agent_pipeline import LeadInput, LeadPulseAgent, LeadQualificationResult

app = FastAPI(
    title="Cynbit LeadPulse AI",
    description="Autonomous Lead Qualification, Semantic Service Matching & CRM Routing API",
    version="1.0.0",
)

agent = LeadPulseAgent()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "cynbit-leadpulse-ai"}


@app.post("/v1/qualify", response_model=LeadQualificationResult)
def qualify_lead(lead: LeadInput) -> LeadQualificationResult:
    """Run the stateful agentic pipeline on a single inbound lead."""
    return agent.run(lead)


@app.post("/v1/qualify/batch", response_model=list[LeadQualificationResult])
def qualify_batch(leads: list[LeadInput]) -> list[LeadQualificationResult]:
    """Batch-qualify multiple inbound leads."""
    return [agent.run(lead) for lead in leads]
