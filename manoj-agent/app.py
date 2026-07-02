"""
app.py — Streamlit frontend for the AI-Powered Resume Screening Tool.

Minimum viable UI (1-Jul scope):
  - Resume PDF upload
  - JD text input (text_area or file upload)
  - "Run Screening" button → flow.kickoff()
  - Results rendering: score, hire/reject, skills, SWOT, justification

No multi-page nav, no custom CSS/theming, no per-agent progress indicators,
no history/persistence, no charts — just st.metric / st.write / st.expander.
"""

from __future__ import annotations

import io
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from flow import ResumeScreeningFlow, ScreeningResult
from tools import extract_text_from_pdf

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="wide",
)

st.title("📄 AI-Powered Resume Screening Tool")
st.caption(
    "Upload a resume (PDF) and paste a job description to get an AI-powered "
    "screening analysis with skill matching, SWOT analysis, and hire/reject "
    "recommendation."
)

# ---------------------------------------------------------------------------
# Input Section
# ---------------------------------------------------------------------------
col_resume, col_jd = st.columns(2)

with col_resume:
    st.subheader("Resume")
    uploaded_resume = st.file_uploader(
        "Upload Resume PDF",
        type=["pdf"],
        help="Upload the candidate's resume in PDF format.",
    )

with col_jd:
    st.subheader("Job Description")
    jd_input_method = st.radio(
        "JD Input Method",
        ["Paste Text", "Upload File"],
        horizontal=True,
        label_visibility="collapsed",
    )

    jd_text = ""
    if jd_input_method == "Paste Text":
        jd_text = st.text_area(
            "Paste the job description below",
            height=300,
            placeholder="Enter the full job description here...",
        )
    else:
        uploaded_jd = st.file_uploader(
            "Upload JD text file",
            type=["txt", "md"],
            help="Upload the job description as a plain text file.",
        )
        if uploaded_jd is not None:
            jd_text = uploaded_jd.read().decode("utf-8")

# ---------------------------------------------------------------------------
# Run Screening
# ---------------------------------------------------------------------------
st.divider()

can_run = uploaded_resume is not None and jd_text.strip() != ""

if st.button("🚀 Run Screening", disabled=not can_run, use_container_width=True):
    if not can_run:
        st.warning("Please upload a resume PDF and provide a job description.")
        st.stop()

    with st.spinner("Running AI screening pipeline... This may take a few minutes."):
        try:
            # ---- Extract text from PDF ----
            resume_bytes = io.BytesIO(uploaded_resume.read())
            resume_text = extract_text_from_pdf(resume_bytes)

            # ---- Initialize and run the flow ----
            flow = ResumeScreeningFlow()
            flow.state.resume_text = resume_text
            flow.state.jd_text = jd_text

            flow.kickoff()

            result: ScreeningResult | None = flow.state.screening_result

            if result is None:
                st.error(
                    "The screening flow completed but did not produce a result. "
                    "Check the agent logs for errors."
                )
                st.stop()

            # Store result in session state for persistence across reruns
            st.session_state["screening_result"] = result

        except ValueError as e:
            st.error(f"PDF Extraction Error: {e}")
            st.stop()
        except Exception as e:
            st.error(f"Screening Error: {e}")
            st.stop()

# ---------------------------------------------------------------------------
# Results Display
# ---------------------------------------------------------------------------
if "screening_result" in st.session_state:
    result: ScreeningResult = st.session_state["screening_result"]

    st.divider()
    st.header("📊 Screening Results")

    # ---- Top-level metrics ----
    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric("Overall Score", f"{result.overall_score:.0%}")
    with metric_cols[1]:
        if result.hire_recommendation:
            st.metric("Recommendation", "✅ HIRE")
        else:
            st.metric("Recommendation", "❌ REJECT")
    with metric_cols[2]:
        st.metric(
            "Skill Match",
            f"{result.skill_match_result.overall_score:.0%}",
        )

    # ---- Candidate Summary ----
    st.subheader("📝 Candidate Summary")
    st.write(result.candidate_summary)

    # ---- Justification ----
    st.subheader("💬 Recommendation Justification")
    st.write(result.justification)

    # ---- Skill Match Details ----
    st.subheader("🔗 Skill Match Details")

    sm = result.skill_match_result

    if sm.missing_critical_skills:
        st.warning(
            f"**Missing Critical Skills:** {', '.join(sm.missing_critical_skills)}"
        )

    st.write(f"**Match Justification:** {sm.justification}")

    if sm.matches:
        # Build a simple table
        match_data = []
        for m in sm.matches:
            match_data.append(
                {
                    "Status": "✅" if m.matched else "❌",
                    "Resume Skill": m.resume_skill,
                    "JD Skill": m.jd_skill,
                    "Similarity": f"{m.similarity:.0%}",
                }
            )
        st.table(match_data)

    # ---- SWOT Analysis ----
    st.subheader("📊 SWOT Analysis")

    swot = result.swot_result

    swot_cols = st.columns(2)
    with swot_cols[0]:
        with st.expander("💪 Strengths", expanded=True):
            for s in swot.strengths:
                st.write(f"• {s}")

        with st.expander("⚠️ Weaknesses", expanded=True):
            for w in swot.weaknesses:
                st.write(f"• {w}")

    with swot_cols[1]:
        with st.expander("🌟 Opportunities", expanded=True):
            for o in swot.opportunities:
                st.write(f"• {o}")

        with st.expander("🔥 Threats", expanded=True):
            for t in swot.threats:
                st.write(f"• {t}")

    st.write(f"**SWOT Summary:** {swot.summary}")
