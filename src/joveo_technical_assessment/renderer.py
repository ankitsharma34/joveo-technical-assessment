from joveo_technical_assessment.schemas import MarketBrief


def brief_to_markdown(brief: MarketBrief) -> str:
    """Deterministically render a validated MarketBrief into readable Markdown."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        "## Executive Summary",
        brief.summary.strip(),
        "",
        "## Hiring Outlook",
        f"**{brief.hiring_outlook.rating}** — {brief.hiring_outlook.reason.strip()}",
        "",
        "## Key Market Insights",
    ]

    for insight in brief.insights:
        lines.append(
            f"- **[{insight.confidence} Confidence | {insight.evidence_count} postings]** "
            f"{insight.claim.strip()} *(Rationale: {insight.rationale.strip()})*"
        )

    top_skills_str = ", ".join(f"`{s}`" for s in brief.recommendations.top_skills)
    lines.extend(
        [
            "",
            "## Recommendations for Job Description",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_title.strip()}",
            f"- **Target Salary Band:** {brief.recommendations.salary_band.strip()}",
            f"- **Top Skills to Lead With:** {top_skills_str}",
            "",
            "## Run Notes & Evidence Audit",
            f"- **Postings Analyzed:** {brief.run_notes.postings_analyzed}",
            f"- **Search Retries Used:** {brief.run_notes.retries_used}",
        ]
    )

    if brief.run_notes.clarifying_qa:
        lines.append("- **Clarifying Q&A:**")
        for qa in brief.run_notes.clarifying_qa:
            lines.append(f"  - {qa.strip()}")
    else:
        lines.append("- **Clarifying Q&A:** None required (initial request was clear).")

    if brief.run_notes.assumptions_and_caveats:
        lines.append("- **Assumptions & Caveats:**")
        for note in brief.run_notes.assumptions_and_caveats:
            lines.append(f"  - {note.strip()}")

    return "\n".join(lines) + "\n"