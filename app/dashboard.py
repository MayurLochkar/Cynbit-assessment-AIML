"""
Cynbit LeadPulse AI — Interactive Streamlit Dashboard.
Run: streamlit run app/dashboard.py
"""

import streamlit as st
from app.agent_pipeline import LeadInput, LeadPulseAgent

st.set_page_config(page_title="Cynbit LeadPulse AI", page_icon="⚡", layout="wide")

st.title("⚡ Cynbit LeadPulse AI — Autonomous Lead Qualification & Routing")
st.caption("Modern AI/ML PoC: Semantic Service Matching (TF-IDF + Cosine) + Stateful Agentic Scoring")

agent = LeadPulseAgent()

PRESETS = {
    "AI Voice & CRM Agent (Hot)": LeadInput(
        name="Aarav Mehta",
        company="FinScale India",
        email="aarav@finscale.in",
        source="LinkedIn",
        message="We need an autonomous AI voice agent and LLM workflow integrated with our HubSpot CRM ASAP. Budget is around $20k.",
    ),
    "Legacy Monolith to AWS (Warm)": LeadInput(
        name="Priya Sharma",
        company="RetailGrid",
        email="priya@retailgrid.com",
        source="Website Form",
        message="Looking to migrate our legacy PHP monolith to AWS microservices next month. Need backend architecture support.",
    ),
    "Technical SEO & Ads (Warm)": LeadInput(
        name="Rohan Verma",
        company="EduSpark",
        email="rohan@eduspark.io",
        source="Performance Ad",
        message="Our Core Web Vitals and technical SEO rankings dropped. Also want to optimize Google Ads funnel conversion.",
    ),
}

with st.sidebar:
    st.header("Quick Presets")
    choice = st.selectbox("Load sample lead", ["Custom"] + list(PRESETS.keys()))

preset = PRESETS.get(choice)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Inbound Lead")
    name = st.text_input("Name", value=preset.name if preset else "Vikram Singh")
    company = st.text_input("Company", value=preset.company if preset else "NovaTech")
    source = st.selectbox(
        "Source",
        ["Website Form", "Performance Ad", "LinkedIn", "Referral", "Email"],
        index=0,
    )
    message = st.text_area(
        "Inquiry Message",
        value=preset.message if preset else "We want to build an AI chatbot and automate document processing this quarter. Budget $10k.",
        height=140,
    )
    run_btn = st.button("🚀 Qualify & Route Lead", type="primary", use_container_width=True)

with col2:
    st.subheader("2. Agentic Output")
    if run_btn:
        lead = LeadInput(name=name, company=company, source=source, message=message)
        result = agent.run(lead)

        m1, m2, m3 = st.columns(3)
        m1.metric("Priority Score", f"{result.priority_score}/100")
        m2.metric("Tier", result.priority_tier)
        m3.metric("Confidence", f"{result.primary_match.confidence:.2f}")

        st.success(f"**Routed To:** {result.primary_match.assigned_pod} ({result.primary_match.service_line})")
        if result.secondary_match:
            st.info(f"**Secondary Match:** {result.secondary_match.service_line} ({result.secondary_match.confidence:.2f})")

        st.write("**Extracted Signals:**", result.signals.model_dump())
        st.text_area("Personalized Outreach Draft", value=result.outreach_draft, height=180)
        st.caption(f"Reasoning: {result.reasoning}")
