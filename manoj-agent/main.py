"""
main.py — CLI entry point for testing the resume screening flow directly.

Usage:
    python main.py --resume path/to/resume.pdf --jd path/to/jd.txt

Bypasses Streamlit; useful for development, debugging, and CI testing.
"""

from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from flow import ResumeScreeningFlow
from tools import extract_text_from_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-Powered Resume Screening Tool — CLI Runner"
    )
    parser.add_argument(
        "--resume",
        required=True,
        help="Path to the candidate's resume PDF",
    )
    parser.add_argument(
        "--jd",
        required=True,
        help="Path to the job description text file",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Step 1: Deterministic PDF text extraction (no LLM)
    # ------------------------------------------------------------------
    print("=" * 60)
    print("📄  Extracting text from resume PDF...")
    print("=" * 60)
    try:
        resume_text = extract_text_from_pdf(args.resume)
    except (FileNotFoundError, ValueError) as e:
        print(f"❌  Error extracting resume: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"✅  Extracted {len(resume_text)} characters from resume.\n")

    # ------------------------------------------------------------------
    # Step 2: Read JD text
    # ------------------------------------------------------------------
    print("📋  Reading job description...")
    try:
        with open(args.jd, "r", encoding="utf-8") as f:
            jd_text = f.read()
    except FileNotFoundError:
        print(f"❌  JD file not found: {args.jd}", file=sys.stderr)
        sys.exit(1)

    if not jd_text.strip():
        print("❌  JD file is empty.", file=sys.stderr)
        sys.exit(1)

    print(f"✅  Read {len(jd_text)} characters from JD.\n")

    # ------------------------------------------------------------------
    # Step 3: Initialize flow, set state, and kick off
    # ------------------------------------------------------------------
    print("=" * 60)
    print("🚀  Starting Resume Screening Flow...")
    print("=" * 60)

    flow = ResumeScreeningFlow()
    flow.state.resume_text = resume_text
    flow.state.jd_text = jd_text

    flow.kickoff()

    # ------------------------------------------------------------------
    # Step 4: Display results
    # ------------------------------------------------------------------
    result = flow.state.screening_result

    if result is None:
        print("\n❌  Flow completed but no screening result was produced.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("📊  SCREENING RESULTS")
    print("=" * 60)

    print(f"\n🎯  Overall Score: {result.overall_score:.1%}")
    print(
        f"{'✅  HIRE' if result.hire_recommendation else '❌  REJECT'}"
    )
    print(f"\n📝  Candidate Summary:\n{result.candidate_summary}")
    print(f"\n💬  Justification:\n{result.justification}")

    # Skill Match Details
    sm = result.skill_match_result
    print(f"\n🔗  Skill Match Score: {sm.overall_score:.1%}")
    if sm.missing_critical_skills:
        print(f"⚠️   Missing Critical Skills: {', '.join(sm.missing_critical_skills)}")

    print("\n   Matched Skills:")
    for m in sm.matches:
        status = "✅" if m.matched else "❌"
        print(f"     {status} {m.resume_skill} ↔ {m.jd_skill} ({m.similarity:.0%})")

    # SWOT
    swot = result.swot_result
    print(f"\n📊  SWOT Analysis:")
    print(f"   Strengths:     {', '.join(swot.strengths)}")
    print(f"   Weaknesses:    {', '.join(swot.weaknesses)}")
    print(f"   Opportunities: {', '.join(swot.opportunities)}")
    print(f"   Threats:       {', '.join(swot.threats)}")
    print(f"   Summary:       {swot.summary}")

    # Also dump full JSON for programmatic consumption
    print("\n" + "=" * 60)
    print("📦  Full JSON Output:")
    print("=" * 60)
    print(json.dumps(result.model_dump(), indent=2, default=str))


if __name__ == "__main__":
    main()
