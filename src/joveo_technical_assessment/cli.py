import argparse
import json
from pathlib import Path
import uuid

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from joveo_technical_assessment.graph import build_graph

console = Console()


def run_scout(request: str, out_dir: Path | None = None, preset_answers: str | None = None) -> dict:
    """Execute the Talent Market Scout graph, handling any HITL interrupt interactively."""
    graph = build_graph()
    thread_id = f"scout-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    console.print(Panel.fit(f"[bold cyan]Hiring Request:[/bold cyan] {request}"))
    result = graph.invoke({"raw_request": request}, config=config)

    questions_asked: list[str] = []
    answers_given: str | None = None

    # Handle Step 2 Human-in-the-Loop interrupt() pause if triggered
    if "__interrupt__" in result and result["__interrupt__"]:
        interrupt_payload = result["__interrupt__"][0].value
        questions_asked = interrupt_payload.get("questions", [])

        console.print("\n[bold yellow]Clarification Needed:[/bold yellow]")
        for idx, q in enumerate(questions_asked, start=1):
            console.print(f"  {idx}. {q}")

        if preset_answers is not None:
            answers_given = preset_answers
            console.print(f"\n[bold green]Provided Answers:[/bold green] {answers_given}\n")
        else:
            answers_given = console.input("\n[bold green]Your answers:[/bold green] ").strip()

        result = graph.invoke(Command(resume=answers_given), config=config)

    brief = result["market_brief"]
    markdown_text = result["brief_markdown"]

    console.print("\n")
    console.print(Markdown(markdown_text))

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "request.txt").write_text(request.strip() + "\n", encoding="utf-8")
        (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (out_dir / "brief.md").write_text(markdown_text, encoding="utf-8")

        if questions_asked:
            (out_dir / "clarifying_questions.json").write_text(
                json.dumps({"questions": questions_asked}, indent=2) + "\n",
                encoding="utf-8",
            )
        if answers_given:
            (out_dir / "user_answers.txt").write_text(answers_given.strip() + "\n", encoding="utf-8")

        console.print(f"[dim]Saved run artifacts to {out_dir}[/dim]")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", help="Hiring request (e.g., 'Senior Data Analyst, Bangalore')")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to save request.txt, brief.json, brief.md, and HITL logs.",
    )
    args = parser.parse_args()
    run_scout(request=args.request, out_dir=args.out_dir)


if __name__ == "__main__":
    main()