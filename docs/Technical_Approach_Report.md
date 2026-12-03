# Technical Approach Report: Cynbit LeadPulse AI

**Prepared for:** Cynbit Technologies Private Limited  
**System:** Cynbit LeadPulse AI — Autonomous Lead Qualification & Service-Routing Engine  

---

## 1. System Architecture

`Cynbit LeadPulse AI` is designed as a **hybrid ML + Agentic LLM** microservice using **FastAPI**, **Pydantic v2**, **Scikit-Learn**, and **Streamlit**.

```text
Inbound Lead (Form / Ads / Email / LinkedIn)
       │
       ▼
[1. Ingest & Validate] ── Pydantic v2 Schema (LeadInput)
       │
       ▼
[2. Signal Extraction] ── Budget Tier, Urgency, Tech Stack Keywords
       │
       ▼
[3. Semantic Matching] ── TF-IDF (1-2 ngrams) + Cosine Similarity vs. Cynbit Catalog
       │
       ▼
[4. Scoring & Routing] ── Weighted 0-100 Score -> P0/P1/P2 + Assigned Cynbit Pod
       │
       ▼
[5. Outreach Drafting] ── Structured Personalized First-Touch Response (LLM / Fallback)
```

---

## 2. Model & Framework Choices

| Component | PoC Choice | Production Upgrade Path | Why This Choice |
| :--- | :--- | :--- | :--- |
| **API & Validation** | **FastAPI + Pydantic v2** | FastAPI + Async Workers (Celery/Temporal) | Type-safe, auto-documented OpenAPI (`/docs`), sub-10ms overhead. |
| **Semantic Matching** | **Scikit-Learn TF-IDF + Cosine Similarity** | `sentence-transformers` (`all-MiniLM-L6-v2`) or OpenAI `text-embedding-3-small` + Qdrant/pgvector | Zero external API dependency in PoC; deterministic, explainable, and fast. |
| **Agentic Orchestration** | **Stateful Python Pipeline (`LeadPulseAgent`)** | **LangGraph** state machine with human-in-the-loop approval | Clean separation of extraction, matching, scoring, and drafting nodes. |
| **LLM Generation** | Deterministic template + `USE_LIVE_LLM` hook | **GPT-4o-mini / Gemini 2.5 Flash** with structured JSON output | Guarantees PoC runs offline while supporting instant LLM swap-in. |
| **Interactive UI** | **Streamlit** | Next.js / React CRM widget embedded in Cynbit Studio | Rapid prototyping for stakeholder demos. |

---

## 3. Data Pipeline

1. **Ingestion:** Accepts JSON payloads via `POST /v1/qualify` or batch arrays via `POST /v1/qualify/batch` (compatible with webhooks from HubSpot, Zoho, or website forms).
2. **Preprocessing:** Normalizes text, strips noise, and tokenizes 1–2 word n-grams.
3. **Feature & Signal Extraction:** Extracts `budget_tier`, `urgency`, and `detected_keywords` across Cynbit's domain vocabulary (`ai`, `agent`, `aws`, `seo`, `tenantease`, `revio`, `bitelevate`).
4. **Vectorization & Matching:** Computes cosine similarity between the inquiry vector and Cynbit's 4 service-line vectors (*Autonomous AI Agents*, *Custom Software & Cloud*, *Digital Marketing & Technical SEO*, *Proprietary SaaS & BitElevate*).
5. **Output:** Returns a strictly typed `LeadQualificationResult` JSON object.

---

## 4. Prompt Engineering Strategy (Production LLM Mode)

When `USE_LIVE_LLM=true` is enabled, the outreach node uses a **role-grounded, constraint-driven system prompt**:
- **Role:** Senior Solutions Architect at Cynbit Technologies.
- **Context Injection:** Injects `primary_match.service_line`, `assigned_pod`, `detected_keywords`, and `cta`.
- **Guardrails:** Prohibits fabricating pricing or timelines; enforces < 120 words; outputs structured JSON `{ "subject": ..., "body": ... }`.

---

## 5. Execution & Deployment Plan

| Phase | Timeline | Milestones |
| :--- | :--- | :--- |
| **Phase 1: PoC & Validation** | Week 1 | FastAPI + Scikit-Learn + Streamlit PoC, `pytest` suite (Completed). |
| **Phase 2: Embeddings & CRM** | Weeks 2–3 | Swap TF-IDF for dense embeddings; connect HubSpot/Zoho webhook + Slack P0 alerts. |
| **Phase 3: Live LLM & Eval** | Week 4 | Enable Gemini/OpenAI structured drafting; log human edits for DSPy/prompt optimization. |
| **Phase 4: Productization** | Weeks 5–6 | Package as a multi-tenant module inside *Cynbit Studio* for B2B clients. |
