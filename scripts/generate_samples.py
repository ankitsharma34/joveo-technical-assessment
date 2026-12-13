from pathlib import Path
from joveo_technical_assessment.cli import run_scout

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"


def generate_all_samples() -> None:
    # 1. Clear request (skips interrupt(), runs straight through)
    run_scout(
        request="Senior Data Analyst, Bangalore",
        out_dir=SAMPLES_DIR / "clear_run",
    )

    # 2. Ambiguous request (triggers Step 2 interrupt(), logs questions, resumes via Command)
    run_scout(
        request="Engineer, Texas",
        preset_answers=(
            "1. Backend Software Engineer (Python/cloud). "
            "2. Focus on Austin, Texas. "
            "3. Senior level, hybrid or on-site."
        ),
        out_dir=SAMPLES_DIR / "ambiguous_run",
    )


if __name__ == "__main__":
    generate_all_samples()