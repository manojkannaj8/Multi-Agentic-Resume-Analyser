"""
flow.py — CrewAI Flow orchestration + Pydantic schemas for the resume screening pipeline.

Contains:
  - All Pydantic data models (ScreeningState, ResumeData, JDData, SkillMatchResult, etc.)
  - ResumeScreeningFlow(Flow[ScreeningState]) with @start/@listen/and_ decorators
  - Each flow step creates a single Agent + Task, runs via Crew.kickoff(),
    and extracts the .pydantic result into self.state

Flow DAG:
  @start() parse_resume  ─┐
                           ├─→ @listen(and_(...)) match_skills
  @start() analyze_jd    ─┘           │
                                      ▼
                           @listen() analyze_swot
                                      │
                                      ▼
                           @listen() make_recommendation
"""

from __future__ import annotations

from typing import Optional

from crewai import Crew, Task
from crewai.flow.flow import Flow, and_, listen, start
from pydantic import BaseModel, Field

from agents import (
    create_jd_analyzer_agent,
    create_recommendation_agent,
    create_resume_parser_agent,
    create_skill_matcher_agent,
    create_swot_analyst_agent,
)

# ---------------------------------------------------------------------------
# Pydantic Sub-Models
# ---------------------------------------------------------------------------


class ExperienceEntry(BaseModel):
    """A single work experience entry from a resume."""

    title: str = Field(default="", description="Job title")
    company: str = Field(default="", description="Company name")
    duration: str = Field(default="", description="Duration or date range")
    description: str = Field(
        default="", description="Key responsibilities and achievements"
    )


class EducationEntry(BaseModel):
    """A single education entry from a resume."""

    degree: str = Field(default="", description="Degree obtained")
    institution: str = Field(default="", description="Institution name")
    year: str = Field(default="", description="Graduation year or date range")


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------


class ResumeData(BaseModel):
    """Structured data extracted from a resume by the Resume Parser Agent."""

    name: str = Field(default="", description="Candidate full name")
    email: str = Field(default="", description="Contact email")
    phone: str = Field(default="", description="Contact phone number")
    skills: list[str] = Field(
        default_factory=list, description="List of technical and soft skills"
    )
    experience: list[ExperienceEntry] = Field(
        default_factory=list, description="Work experience entries"
    )
    education: list[EducationEntry] = Field(
        default_factory=list, description="Education entries"
    )
    certifications: list[str] = Field(
        default_factory=list, description="Professional certifications"
    )
    summary: str = Field(
        default="", description="Brief professional summary from the resume"
    )


class JDData(BaseModel):
    """Structured data extracted from a job description by the JD Analyzer Agent."""

    title: str = Field(default="", description="Job title")
    company: str = Field(default="", description="Company name")
    required_skills: list[str] = Field(
        default_factory=list, description="Must-have skills"
    )
    preferred_skills: list[str] = Field(
        default_factory=list, description="Nice-to-have skills"
    )
    experience_required: str = Field(
        default="", description="Experience requirement (e.g. '3+ years')"
    )
    education_required: str = Field(
        default="", description="Minimum education requirement"
    )
    responsibilities: list[str] = Field(
        default_factory=list, description="Key job responsibilities"
    )
    summary: str = Field(
        default="", description="Brief summary of the role"
    )


class SkillMatch(BaseModel):
    """A single skill comparison between resume and JD."""

    resume_skill: str = Field(description="Skill from the candidate's resume")
    jd_skill: str = Field(description="Corresponding skill from the JD")
    similarity: float = Field(
        description="Semantic similarity score between 0.0 and 1.0"
    )
    matched: bool = Field(description="Whether this counts as a match")


class SkillMatchResult(BaseModel):
    """Output from the Skill Matcher Agent."""

    overall_score: float = Field(
        description="Overall match score between 0.0 and 1.0"
    )
    matches: list[SkillMatch] = Field(
        default_factory=list,
        description="Per-skill match details",
    )
    missing_critical_skills: list[str] = Field(
        default_factory=list,
        description="Required JD skills not found in the resume",
    )
    justification: str = Field(
        default="", description="Brief justification for the overall score"
    )


class SWOTResult(BaseModel):
    """SWOT analysis of candidate fit for the role."""

    strengths: list[str] = Field(
        default_factory=list,
        description="Internal strengths of the candidate relative to the role",
    )
    weaknesses: list[str] = Field(
        default_factory=list,
        description="Internal weaknesses or gaps of the candidate",
    )
    opportunities: list[str] = Field(
        default_factory=list,
        description="External opportunities (market demand, growth, etc.)",
    )
    threats: list[str] = Field(
        default_factory=list,
        description="External threats (competition, role changes, etc.)",
    )
    summary: str = Field(
        default="", description="One-paragraph SWOT summary"
    )


class ScreeningResult(BaseModel):
    """Final screening output — synthesized from all prior analysis."""

    overall_score: float = Field(
        description="Final composite score between 0.0 and 1.0"
    )
    skill_match_result: SkillMatchResult = Field(
        description="Detailed skill match analysis"
    )
    swot_result: SWOTResult = Field(
        description="SWOT analysis of candidate fit"
    )
    hire_recommendation: bool = Field(
        description="True = Hire, False = Reject"
    )
    candidate_summary: str = Field(
        description="Concise summary of the candidate's profile"
    )
    justification: str = Field(
        description="Thorough justification for the hire/reject decision"
    )


# ---------------------------------------------------------------------------
# Flow State
# ---------------------------------------------------------------------------


class ScreeningState(BaseModel):
    """Shared state for the ResumeScreeningFlow.

    Raw text fields (resume_text, jd_text) are set before kickoff() by the
    deterministic PDF extraction step. All subsequent agents receive only
    structured Pydantic sub-objects to keep token counts low.
    """

    # Raw text — set before kickoff, consumed only by @start agents
    resume_text: str = ""
    jd_text: str = ""

    # Intermediate structured results — populated by agents
    resume_data: Optional[ResumeData] = None
    jd_data: Optional[JDData] = None
    skill_match_result: Optional[SkillMatchResult] = None
    swot_result: Optional[SWOTResult] = None

    # Final output
    screening_result: Optional[ScreeningResult] = None


# ---------------------------------------------------------------------------
# Flow Definition
# ---------------------------------------------------------------------------


class ResumeScreeningFlow(Flow[ScreeningState]):
    """Orchestrates the resume screening pipeline using CrewAI Flow.

    Flow DAG:
      @start() parse_resume  ──┐
                                ├──→ @listen(and_(...)) match_skills
      @start() analyze_jd   ──┘            │
                                           ▼
                              @listen() analyze_swot
                                           │
                                           ▼
                              @listen() make_recommendation
    """

    # ------------------------------------------------------------------
    # Step 1a: Parse Resume (Ollama)
    # ------------------------------------------------------------------

    @start()
    def parse_resume(self) -> str:
        """Extract structured resume data from raw text using the Resume Parser Agent."""
        agent = create_resume_parser_agent()
        task = Task(
            description=(
                "Parse the following raw resume text and extract structured information.\n\n"
                "RESUME TEXT:\n"
                f"{self.state.resume_text}\n\n"
                "Extract: name, email, phone, skills (as a flat list), "
                "work experience (title, company, duration, description for each), "
                "education (degree, institution, year for each), certifications, "
                "and a brief professional summary.\n"
                "If any field is not present in the resume, leave it as empty string or empty list.\n"
                "Do NOT fabricate any information."
            ),
            expected_output=(
                "A structured JSON object with fields: name, email, phone, skills, "
                "experience, education, certifications, summary."
            ),
            agent=agent,
            output_pydantic=ResumeData,
        )
        crew = Crew(agents=[agent], tasks=[task], verbose=True)
        result = crew.kickoff()

        # Extract the Pydantic object from the task output
        resume_data = result.pydantic
        if resume_data is None:
            # Fallback: try to parse from raw output
            resume_data = ResumeData.model_validate_json(result.raw)

        self.state.resume_data = resume_data
        return "resume_parsed"

    # ------------------------------------------------------------------
    # Step 1b: Analyze JD (Ollama) — runs in parallel with parse_resume
    # ------------------------------------------------------------------

    @start()
    def analyze_jd(self) -> str:
        """Extract structured JD data from raw text using the JD Analyzer Agent."""
        agent = create_jd_analyzer_agent()
        task = Task(
            description=(
                "Analyze the following job description and extract structured information.\n\n"
                "JOB DESCRIPTION TEXT:\n"
                f"{self.state.jd_text}\n\n"
                "Extract: title, company, required_skills (must-have), "
                "preferred_skills (nice-to-have), experience_required, "
                "education_required, responsibilities, and a brief summary.\n"
                "If any field is not present in the JD, leave it as empty string or empty list.\n"
                "Do NOT fabricate any information."
            ),
            expected_output=(
                "A structured JSON object with fields: title, company, required_skills, "
                "preferred_skills, experience_required, education_required, "
                "responsibilities, summary."
            ),
            agent=agent,
            output_pydantic=JDData,
        )
        crew = Crew(agents=[agent], tasks=[task], verbose=True)
        result = crew.kickoff()

        jd_data = result.pydantic
        if jd_data is None:
            jd_data = JDData.model_validate_json(result.raw)

        self.state.jd_data = jd_data
        return "jd_analyzed"

    # ------------------------------------------------------------------
    # Step 2: Skill Matching (Groq) — waits for both parse_resume AND analyze_jd
    # ------------------------------------------------------------------

    @listen(and_(parse_resume, analyze_jd))
    def match_skills(self) -> str:
        """Perform semantic skill matching between parsed resume and JD data."""
        resume = self.state.resume_data
        jd = self.state.jd_data

        agent = create_skill_matcher_agent()
        task = Task(
            description=(
                "Perform semantic skill matching between the candidate's skills and "
                "the job requirements.\n\n"
                f"CANDIDATE SKILLS: {resume.skills}\n"
                f"CANDIDATE EXPERIENCE SUMMARY: {resume.summary}\n\n"
                f"REQUIRED SKILLS: {jd.required_skills}\n"
                f"PREFERRED SKILLS: {jd.preferred_skills}\n"
                f"ROLE: {jd.title} at {jd.company}\n\n"
                "For each required and preferred skill in the JD, find the closest "
                "matching skill in the candidate's profile. Use semantic understanding — "
                "e.g., 'React.js' matches 'React', 'PostgreSQL' covers 'SQL databases'.\n\n"
                "Produce:\n"
                "1. overall_score (0.0–1.0): weighted match percentage\n"
                "2. matches: list of {resume_skill, jd_skill, similarity (0.0–1.0), matched (bool)}\n"
                "3. missing_critical_skills: required JD skills with no match\n"
                "4. justification: brief explanation of the score\n\n"
                "Weight required skills more heavily than preferred skills."
            ),
            expected_output=(
                "A structured JSON object with fields: overall_score, matches, "
                "missing_critical_skills, justification."
            ),
            agent=agent,
            output_pydantic=SkillMatchResult,
        )
        crew = Crew(agents=[agent], tasks=[task], verbose=True)
        result = crew.kickoff()

        skill_match = result.pydantic
        if skill_match is None:
            skill_match = SkillMatchResult.model_validate_json(result.raw)

        self.state.skill_match_result = skill_match
        return "skills_matched"

    # ------------------------------------------------------------------
    # Step 3: SWOT Analysis (Groq) — waits for skill matching
    # ------------------------------------------------------------------

    @listen(match_skills)
    def analyze_swot(self) -> str:
        """Produce a SWOT analysis of the candidate's fit for the role."""
        resume = self.state.resume_data
        jd = self.state.jd_data
        skill_match = self.state.skill_match_result

        agent = create_swot_analyst_agent()
        task = Task(
            description=(
                "Produce a SWOT analysis of the candidate's fit for this role.\n\n"
                f"CANDIDATE: {resume.name}\n"
                f"CANDIDATE SKILLS: {resume.skills}\n"
                f"CANDIDATE SUMMARY: {resume.summary}\n"
                f"EXPERIENCE COUNT: {len(resume.experience)} roles\n"
                f"EDUCATION: {[e.degree + ' from ' + e.institution for e in resume.education]}\n"
                f"CERTIFICATIONS: {resume.certifications}\n\n"
                f"ROLE: {jd.title} at {jd.company}\n"
                f"ROLE SUMMARY: {jd.summary}\n\n"
                f"SKILL MATCH SCORE: {skill_match.overall_score}\n"
                f"MISSING CRITICAL SKILLS: {skill_match.missing_critical_skills}\n"
                f"MATCH JUSTIFICATION: {skill_match.justification}\n\n"
                "Provide:\n"
                "- strengths: internal candidate strengths relative to this role\n"
                "- weaknesses: internal gaps or concerns\n"
                "- opportunities: external factors favoring this hire\n"
                "- threats: external risks or concerns\n"
                "- summary: one-paragraph overall SWOT assessment\n\n"
                "Be specific — reference actual skills, experience, and role requirements."
            ),
            expected_output=(
                "A structured JSON object with fields: strengths, weaknesses, "
                "opportunities, threats, summary."
            ),
            agent=agent,
            output_pydantic=SWOTResult,
        )
        crew = Crew(agents=[agent], tasks=[task], verbose=True)
        result = crew.kickoff()

        swot = result.pydantic
        if swot is None:
            swot = SWOTResult.model_validate_json(result.raw)

        self.state.swot_result = swot
        return "swot_analyzed"

    # ------------------------------------------------------------------
    # Step 4: Final Recommendation (Groq) — waits for SWOT
    # ------------------------------------------------------------------

    @listen(analyze_swot)
    def make_recommendation(self) -> str:
        """Synthesize all analysis into a final hire/reject recommendation."""
        resume = self.state.resume_data
        jd = self.state.jd_data
        skill_match = self.state.skill_match_result
        swot = self.state.swot_result

        agent = create_recommendation_agent()
        task = Task(
            description=(
                "Make a final hiring recommendation for this candidate.\n\n"
                f"CANDIDATE: {resume.name}\n"
                f"ROLE: {jd.title} at {jd.company}\n\n"
                f"SKILL MATCH SCORE: {skill_match.overall_score}\n"
                f"MATCHED SKILLS: {[m.resume_skill for m in skill_match.matches if m.matched]}\n"
                f"MISSING CRITICAL SKILLS: {skill_match.missing_critical_skills}\n"
                f"SKILL MATCH JUSTIFICATION: {skill_match.justification}\n\n"
                f"SWOT STRENGTHS: {swot.strengths}\n"
                f"SWOT WEAKNESSES: {swot.weaknesses}\n"
                f"SWOT OPPORTUNITIES: {swot.opportunities}\n"
                f"SWOT THREATS: {swot.threats}\n"
                f"SWOT SUMMARY: {swot.summary}\n\n"
                "Produce:\n"
                "1. overall_score (0.0–1.0): final composite score\n"
                "2. hire_recommendation: true = Hire, false = Reject\n"
                "3. candidate_summary: 2-3 sentence summary of the candidate\n"
                "4. justification: thorough justification referencing specific evidence\n\n"
                "Also include the full skill_match_result and swot_result in your output.\n"
                "Be decisive — commit to Hire or Reject with clear reasoning."
            ),
            expected_output=(
                "A structured JSON object with fields: overall_score, "
                "skill_match_result, swot_result, hire_recommendation, "
                "candidate_summary, justification."
            ),
            agent=agent,
            output_pydantic=ScreeningResult,
        )

        # Provide context so the agent can echo back the full sub-results
        crew = Crew(agents=[agent], tasks=[task], verbose=True)
        result = crew.kickoff()

        screening = result.pydantic
        if screening is None:
            screening = ScreeningResult.model_validate_json(result.raw)

        self.state.screening_result = screening
        return "recommendation_complete"
