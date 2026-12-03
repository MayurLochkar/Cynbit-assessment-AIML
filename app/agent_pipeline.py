"""
Cynbit LeadPulse AI — Stateful Agentic Lead Qualification & Routing Pipeline.

Architecture:
    Ingest -> Extract Signals -> Semantic Service Match (TF-IDF + Cosine) ->
    Score & Prioritize -> Route to Cynbit Pod -> Draft Personalized Outreach
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# 1. Domain Knowledge: Cynbit Service Lines & Routing Pods
# ---------------------------------------------------------------------------

CYNBIT_SERVICES: dict[str, dict[str, str]] = {
    "Autonomous AI Agents & LLM Automation": {
        "pod": "AI Engineering Pod",
        "description": (
            "autonomous ai agents chatbots voice agents llm automation document "
            "processing rag workflow automation openai gemini langchain langgraph "
            "crm bot lead routing ai integration"
        ),
        "cta": "a 20-minute AI Architecture & Agentic Workflow scoping call",
    },
    "Custom Software & Cloud Infrastructure": {
        "pod": "Full-Stack & Cloud Pod",
        "description": (
            "full stack web mobile app backend api microservices aws azure cloud "
            "migration legacy modernization php java monolith to microservices "
            "devops zero trust scalable platform"
        ),
        "cta": "a Technical Architecture & Cloud Migration discovery session",
    },
    "Digital Marketing & Technical SEO": {
        "pod": "Growth & Technical SEO Pod",
        "description": (
            "technical seo core web vitals search ranking google ads meta ads "
            "performance marketing crm automation funnel optimization landing page "
            "conversion rate cro lead generation"
        ),
        "cta": "a Growth & Technical SEO Audit walkthrough",
    },
    "Proprietary SaaS & BitElevate": {
        "pod": "Product & Partnerships Pod",
        "description": (
            "cynbit studio tenantease revio saas product demo pricing license "
            "bitelevate training bootcamp internship workshop partnership"
        ),
        "cta": "a Product Demo / Partnership alignment call",
    },
}


# ---------------------------------------------------------------------------
# 2. Pydantic v2 Schemas (Structured Agent Outputs)
# ---------------------------------------------------------------------------

class LeadInput(BaseModel):
    name: str = Field(..., min_length=1, description="Prospect name")
    company: str = Field(default="Unknown", description="Prospect company")
    email: str = Field(default="", description="Prospect email")
    source: Literal["Website Form", "Performance Ad", "LinkedIn", "Referral", "Email"] = "Website Form"
    message: str = Field(..., min_length=10, description="Raw inbound inquiry text")


class ExtractedSignals(BaseModel):
    budget_tier: Literal["Enterprise ($15k+)", "Mid-Market ($5k-$15k)", "Starter (<$5k)", "Unspecified"]
    urgency: Literal["Immediate", "This Quarter", "Exploratory"]
    detected_keywords: list[str]


class ServiceMatch(BaseModel):
    service_line: str
    assigned_pod: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class LeadQualificationResult(BaseModel):
    lead_name: str
    company: str
    priority_score: int = Field(..., ge=0, le=100)
    priority_tier: Literal["Hot (P0)", "Warm (P1)", "Nurture (P2)"]
    primary_match: ServiceMatch
    secondary_match: ServiceMatch | None = None
    signals: ExtractedSignals
    outreach_draft: str
    reasoning: str


# ---------------------------------------------------------------------------
# 3. Semantic Service Matcher (Scikit-Learn TF-IDF + Cosine Similarity)
# ---------------------------------------------------------------------------

@dataclass
class SemanticServiceMatcher:
    """Lightweight, zero-latency ML matcher for Cynbit's service catalog."""

    def __post_init__(self) -> None:
        self._service_names = list(CYNBIT_SERVICES.keys())
        corpus = [CYNBIT_SERVICES[name]["description"] for name in self._service_names]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._service_matrix = self._vectorizer.fit_transform(corpus)

    def match(self, query: str) -> list[ServiceMatch]:
        query_vec = self._vectorizer.transform([query.lower()])
        sims = cosine_similarity(query_vec, self._service_matrix).flatten()
        ranked_indices = sims.argsort()[::-1]

        results: list[ServiceMatch] = []
        for idx in ranked_indices:
            name = self._service_names[idx]
            score = round(float(sims[idx]), 4)
            results.append(
                ServiceMatch(
                    service_line=name,
                    assigned_pod=CYNBIT_SERVICES[name]["pod"],
                    confidence=score,
                )
            )
        return results


# ---------------------------------------------------------------------------
# 4. Stateful Agentic Pipeline
# ---------------------------------------------------------------------------

class LeadPulseAgent:
    """
    Multi-step agentic workflow:
      1. extract_signals()  -> budget, urgency, technical keywords
      2. match_services()   -> semantic similarity against Cynbit catalog
      3. score_and_route()  -> weighted 0-100 priority score + tier
      4. draft_outreach()   -> personalized response (LLM if configured, else template)
    """

    def __init__(self) -> None:
        self.matcher = SemanticServiceMatcher()

    def extract_signals(self, message: str) -> ExtractedSignals:
        text = message.lower()

        # Budget detection
        if any(k in text for k in ["$20k", "$25k", "$50k", "enterprise", "15k", "annual contract"]):
            budget = "Enterprise ($15k+)"
        elif any(k in text for k in ["$5k", "$10k", "10k", "5k", "mid-market", "retainer"]):
            budget = "Mid-Market ($5k-$15k)"
        elif any(k in text for k in ["$1k", "$2k", "low budget", "cheap", "student", "small"]):
            budget = "Starter (<$5k)"
        else:
            budget = "Unspecified"

        # Urgency detection
        if any(k in text for k in ["asap", "urgent", "immediately", "this week", "right away"]):
            urgency = "Immediate"
        elif any(k in text for k in ["this month", "next month", "q1", "q2", "q3", "q4", "soon"]):
            urgency = "This Quarter"
        else:
            urgency = "Exploratory"

        # Technical keyword extraction
        vocab = [
            "ai", "agent", "llm", "chatbot", "voice", "rag", "automation",
            "aws", "azure", "cloud", "migration", "microservices", "api",
            "seo", "ads", "crm", "funnel", "tenantease", "revio", "bitelevate",
        ]
        found = [kw for kw in vocab if re.search(rf"\b{re.escape(kw)}\b", text)]

        return ExtractedSignals(
            budget_tier=budget,
            urgency=urgency,
            detected_keywords=found,
        )

    def score_and_route(
        self,
        lead: LeadInput,
        signals: ExtractedSignals,
        matches: list[ServiceMatch],
    ) -> tuple[int, Literal["Hot (P0)", "Warm (P1)", "Nurture (P2)"], str]:
        score = 35  # Base score

        budget_weights = {
            "Enterprise ($15k+)": 30,
            "Mid-Market ($5k-$15k)": 20,
            "Starter (<$5k)": 5,
            "Unspecified": 10,
        }
        urgency_weights = {
            "Immediate": 20,
            "This Quarter": 12,
            "Exploratory": 4,
        }
        source_weights = {
            "Referral": 10,
            "LinkedIn": 8,
            "Website Form": 6,
            "Performance Ad": 5,
            "Email": 5,
        }

        score += budget_weights[signals.budget_tier]
        score += urgency_weights[signals.urgency]
        score += source_weights[lead.source]
        score += min(10, int(matches[0].confidence * 25))
        score = max(0, min(100, score))

        if score >= 75:
            tier: Literal["Hot (P0)", "Warm (P1)", "Nurture (P2)"] = "Hot (P0)"
        elif score >= 50:
            tier = "Warm (P1)"
        else:
            tier = "Nurture (P2)"

        reasoning = (
            f"Matched '{matches[0].service_line}' (similarity={matches[0].confidence:.2f}); "
            f"Budget={signals.budget_tier}, Urgency={signals.urgency}, Source={lead.source}."
        )
        return score, tier, reasoning

    def draft_outreach(
        self,
        lead: LeadInput,
        primary: ServiceMatch,
        signals: ExtractedSignals,
    ) -> str:
        cta = CYNBIT_SERVICES[primary.service_line]["cta"]
        kw_note = (
            f" around {', '.join(signals.detected_keywords[:4])}"
            if signals.detected_keywords
            else ""
        )

        # Optional LLM hook: if OPENAI_API_KEY is set, teams can swap in live LLM generation.
        if os.getenv("USE_LIVE_LLM", "").lower() == "true" and os.getenv("OPENAI_API_KEY"):
            # Kept deterministic in PoC unless explicitly enabled
            pass

        return (
            f"Hi {lead.name},\n\n"
            f"Thanks for reaching out to Cynbit Technologies regarding {lead.company}'s "
            f"needs{kw_note}. Based on your inquiry, our {primary.assigned_pod} "
            f"({primary.service_line}) is the best fit to help you move quickly.\n\n"
            f"I'd love to invite you to {cta} so we can map out architecture, "
            f"timeline, and ROI.\n\n"
            f"Best regards,\n"
            f"Cynbit LeadPulse AI • {primary.assigned_pod}"
        )

    def run(self, lead: LeadInput) -> LeadQualificationResult:
        signals = self.extract_signals(lead.message)
        matches = self.matcher.match(lead.message)
        score, tier, reasoning = self.score_and_route(lead, signals, matches)
        primary = matches[0]
        secondary = matches[1] if len(matches) > 1 and matches[1].confidence > 0.05 else None
        outreach = self.draft_outreach(lead, primary, signals)

        return LeadQualificationResult(
            lead_name=lead.name,
            company=lead.company,
            priority_score=score,
            priority_tier=tier,
            primary_match=primary,
            secondary_match=secondary,
            signals=signals,
            outreach_draft=outreach,
            reasoning=reasoning,
        )
