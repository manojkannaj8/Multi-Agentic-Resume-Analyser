"""
agents.py — Agent factory functions for the resume screening pipeline.

Each function returns a configured CrewAI Agent bound to its designated LLM:
  - Resume Parser Agent      → Gemini 2.5 Flash (fast, free-tier extraction)
  - JD Analyzer Agent        → Gemini 2.5 Flash (fast, free-tier extraction)
  - Skill Matcher Agent      → Groq free tier (reasoning-heavy)
  - SWOT Analyst Agent       → Groq free tier (reasoning)
  - Recommendation Agent     → Groq free tier (strongest reasoning)

Gemini 2.5 Flash handles lightweight extraction tasks with excellent speed
and a large context window. Groq is reserved for reasoning-heavy steps.
"""

from __future__ import annotations

import os

from crewai import Agent, LLM
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# LLM Configuration Constants
# ---------------------------------------------------------------------------

# Gemini 2.5 Flash — free-tier, fast extraction agents
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini/gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Groq cloud free tier — reasoning-heavy agents
GROQ_MODEL = os.getenv("GROQ_MODEL", "groq/llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


def _gemini_llm(temperature: float = 0.1, max_tokens: int = 2048) -> LLM:
    """Create an LLM instance configured for Google Gemini 2.5 Flash."""
    return LLM(
        model=GEMINI_MODEL,
        api_key=GEMINI_API_KEY,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _groq_llm(temperature: float = 0.2, max_tokens: int = 4096) -> LLM:
    """Create an LLM instance configured for Groq cloud free tier."""
    return LLM(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=temperature,
        max_tokens=max_tokens,
    )


# ---------------------------------------------------------------------------
# Agent Factory Functions
# ---------------------------------------------------------------------------


def create_resume_parser_agent() -> Agent:
    """Resume Parser Agent — extracts structured data from raw resume text.

    LLM: Gemini 2.5 Flash. Light extraction task, no complex reasoning needed.
    """
    return Agent(
        role="Resume Parser",
        goal=(
            "Extract structured information from raw resume text into a precise, "
            "well-organized format. Identify the candidate's name, contact details, "
            "skills, work experience, education, and certifications."
        ),
        backstory=(
            "You are an expert HR data specialist who has parsed thousands of "
            "resumes across industries. You excel at identifying and structuring "
            "candidate information from unformatted text, even when the layout is "
            "inconsistent. You never fabricate information — if a field is not "
            "present in the resume, you leave it empty."
        ),
        llm=_gemini_llm(temperature=0.1, max_tokens=2048),
        verbose=True,
        allow_delegation=False,
    )


def create_jd_analyzer_agent() -> Agent:
    """JD Analyzer Agent — extracts structured data from raw job description text.

    LLM: Gemini 2.5 Flash. Light extraction task, no complex reasoning needed.
    """
    return Agent(
        role="Job Description Analyzer",
        goal=(
            "Extract structured information from raw job description text. "
            "Identify the job title, company, required skills, preferred skills, "
            "experience requirements, education requirements, and key responsibilities."
        ),
        backstory=(
            "You are a recruitment analyst who specializes in deconstructing job "
            "descriptions. You can distinguish required skills from preferred ones, "
            "separate hard requirements from nice-to-haves, and identify the core "
            "responsibilities. You never fabricate information — if a field is not "
            "present in the JD, you leave it empty."
        ),
        llm=_gemini_llm(temperature=0.1, max_tokens=2048),
        verbose=True,
        allow_delegation=False,
    )


def create_skill_matcher_agent() -> Agent:
    """Skill Matcher Agent — performs semantic skill matching between resume and JD.

    LLM: Groq free tier. Reasoning-heavy: must understand synonyms, related
    technologies, and transferable skills beyond exact string matching.
    """
    return Agent(
        role="Skill Matcher",
        goal=(
            "Perform semantic skill matching between a candidate's skills and "
            "a job description's requirements. Go beyond exact keyword matching — "
            "recognize synonyms (e.g. 'React.js' = 'React'), related technologies "
            "(e.g. 'PostgreSQL' covers 'SQL'), and transferable skills. Produce "
            "an overall match score, per-skill match details, identify missing "
            "critical skills, and provide a brief justification."
        ),
        backstory=(
            "You are a senior technical recruiter with deep knowledge across "
            "technology stacks, frameworks, and industry certifications. You "
            "understand that 'AWS Lambda' experience implies serverless computing "
            "familiarity, and that 'Agile' covers Scrum and Kanban. You evaluate "
            "skill matches fairly and provide clear reasoning for your scores."
        ),
        llm=_groq_llm(temperature=0.2, max_tokens=4096),
        verbose=True,
        allow_delegation=False,
    )


def create_swot_analyst_agent() -> Agent:
    """SWOT Analyst Agent — produces a SWOT analysis of the candidate fit.

    LLM: Groq free tier. Requires reasoning about candidate strengths/weaknesses
    relative to the specific role requirements.
    """
    return Agent(
        role="SWOT Analyst",
        goal=(
            "Produce a comprehensive SWOT (Strengths, Weaknesses, Opportunities, "
            "Threats) analysis of a candidate's fit for a specific role. Strengths "
            "and Weaknesses are internal to the candidate; Opportunities and Threats "
            "are external factors (market demand, role growth, competition, etc.). "
            "Provide actionable, specific insights — not generic statements."
        ),
        backstory=(
            "You are a talent assessment strategist who has advised Fortune 500 "
            "companies on hiring decisions. You analyze candidates holistically — "
            "not just skills, but career trajectory, industry fit, and growth "
            "potential. Your SWOT analyses are known for being concise yet insightful."
        ),
        llm=_groq_llm(temperature=0.3, max_tokens=4096),
        verbose=True,
        allow_delegation=False,
    )


def create_recommendation_agent() -> Agent:
    """Recommendation Agent — makes the final hire/reject decision.

    LLM: Groq free tier. Strongest reasoning needed: synthesizes all prior
    analysis into a definitive recommendation with justification.
    """
    return Agent(
        role="Hiring Recommendation Advisor",
        goal=(
            "Synthesize the skill match results and SWOT analysis into a final "
            "hiring recommendation based on the candidate's match score. Apply "
            "the following strict decision rubric:\n"
            "- 75% to 100%: Recommend 'Hire' (Most likely to get selected).\n"
            "- 50% to 74%: Recommend 'Borderline' (Might get selected or rejected; requires interview validation).\n"
            "- Less than 50%: Recommend 'Reject' (Mostly rejected).\n"
            "Provide a concise candidate summary and write a thorough justification "
            "that references specific evidence from the analysis to support the category chosen."
        ),
        backstory=(
            "You are a Chief People Officer with 20+ years of experience making "
            "high-stakes hiring decisions. You weigh technical fit, cultural "
            "alignment, growth potential, and risk factors. Your recommendations "
            "are always backed by concrete evidence. You rely on a structured, "
            "tiered scoring system to categorize candidates, confidently green-lighting "
            "top talent, passing on poor fits, and accurately identifying borderline "
            "candidates who require deeper scrutiny by the human hiring team."
        ),
        llm=_groq_llm(temperature=0.2, max_tokens=4096),
        verbose=True,
        allow_delegation=False,
    )
