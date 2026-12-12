from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from joveo_technical_assessment.llm import get_llm
from joveo_technical_assessment.schemas import IntakeAssessment
from joveo_technical_assessment.state import ScoutState

INTAKE_SYSTEM_PROMPT = """You are a talent market intake specialist.
Analyze the user's hiring request and extract structured search parameters.

Rules for `is_clear`:
- Set `is_clear = True` if BOTH the job role/function AND the target geography (city, metro area, or specific country) are clear enough to run a targeted job search (e.g., "Data Analyst, Bangalore", "Senior React Developer in London").
- Set `is_clear = False` if the role is overly broad/ambiguous (e.g., "Engineer", "Manager", "Analyst" without discipline) OR the geography is too broad/ambiguous (e.g., a large US state like "Texas" or "California" without knowing city vs. statewide, or missing location entirely).
- When `is_clear = False`, generate 1 to 3 concise, high-impact clarifying questions for a hiring manager.
- Map `country_code` to lowercase 2-letter ISO codes supported by Adzuna (e.g., 'in' for India, 'us' for USA, 'gb' for UK, 'ca' for Canada, 'au' for Australia, 'de' for Germany, 'sg' for Singapore) and set `target_currency` accordingly (INR, USD, GBP, CAD, AUD, EUR, SGD)."""


def intake_node(state: ScoutState) -> dict:
    """Step 1: Parse the raw hiring request and evaluate whether clarification is needed."""
    llm = get_llm(temperature=0.0).with_structured_output(IntakeAssessment)
    assessment: IntakeAssessment = llm.invoke(
        [
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(content=f"Hiring request: {state['raw_request']}"),
        ]
    )

    notes = []
    if assessment.is_clear:
        notes.append(
            f"Intake clear: role='{assessment.role}', location='{assessment.location}' ({assessment.country_code.upper()})."
        )

    return {
        "role": assessment.role,
        "location": assessment.location,
        "country_code": assessment.country_code.lower(),
        "seniority": assessment.seniority,
        "work_mode": assessment.work_mode,
        "target_currency": assessment.target_currency.upper(),
        "is_clear": assessment.is_clear,
        "clarifying_questions": assessment.clarifying_questions,
        "retry_count": 0,
        "run_notes": notes,
    }


def clarify_node(state: ScoutState) -> dict:
    """Step 2 (HITL): Pause execution via interrupt() and await user answers."""
    questions = state.get("clarifying_questions") or [
        "Could you specify the exact job title/discipline and target city or region?"
    ]
    user_answers = interrupt(
        {
            "type": "clarification_needed",
            "questions": questions,
        }
    )
    answer_text = str(user_answers).strip()
    qa_summary = f"Questions: {questions} | User answers: {answer_text}"

    return {
        "clarifying_answers": answer_text,
        "run_notes": [qa_summary],
    }


REFINE_SYSTEM_PROMPT = """You are a talent market intake specialist.
Combine the original hiring request, the clarifying questions asked, and the user's answers into finalized search parameters.
- Always set `is_clear = True` and `clarifying_questions = []`.
- If the user's answer is still broad or vague (e.g., "any tech role" or "anywhere in Texas"), commit to the most standard commercial interpretation (e.g., "Software Engineer", "Texas") so the search can proceed cleanly without re-asking."""


def refine_request_node(state: ScoutState) -> dict:
    """Merge clarifying answers into finalized role, location, and constraints."""
    llm = get_llm(temperature=0.0).with_structured_output(IntakeAssessment)
    prompt = (
        f"Original request: {state['raw_request']}\n"
        f"Initial parsed role: {state.get('role')}, location: {state.get('location')}\n"
        f"Questions asked: {state.get('clarifying_questions')}\n"
        f"User answers: {state.get('clarifying_answers')}"
    )
    refined: IntakeAssessment = llm.invoke(
        [
            SystemMessage(content=REFINE_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "role": refined.role,
        "location": refined.location,
        "country_code": refined.country_code.lower(),
        "seniority": refined.seniority or state.get("seniority"),
        "work_mode": refined.work_mode or state.get("work_mode"),
        "target_currency": refined.target_currency.upper(),
        "is_clear": True,
        "clarifying_questions": [],
        "run_notes": [
            f"Refined target after clarification: role='{refined.role}', location='{refined.location}' ({refined.country_code.upper()})."
        ],
    }