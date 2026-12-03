# Cynbit LeadPulse AI — AI/ML Engineer Intern Assessment

A complete, production-structured AI/ML Proof of Concept and strategic analysis for **Cynbit Technologies**.

## Deliverables
1. **AI Opportunity Report:** [`docs/AI_Opportunity_Report.md`](docs/AI_Opportunity_Report.md)
2. **Technical Approach Report:** [`docs/Technical_Approach_Report.md`](docs/Technical_Approach_Report.md)
3. **Functional AI/ML PoC:**
   - **FastAPI Backend:** `app/main.py`
   - **Agentic ML Pipeline:** `app/agent_pipeline.py` (Scikit-Learn TF-IDF + Cosine Similarity + Stateful Scoring & Routing)
   - **Streamlit Dashboard:** `app/dashboard.py`
   - **Automated Tests:** `tests/test_pipeline.py`

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run automated tests
pytest -v

# 2. Start FastAPI server
uvicorn app.main:app --reload

# 3. Start Streamlit interactive UI
streamlit run app/dashboard.py
```
