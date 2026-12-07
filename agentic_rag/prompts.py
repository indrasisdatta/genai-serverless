"""Prompt file loader for versioned .txt templates."""

from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_prompt(name: str) -> str:
    """
    Load a prompt template from the prompts/ directory.

    Args:
        name: Prompt filename without .txt extension (e.g., "qa_grade")

    Returns:
        Prompt template string
    """
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path}")
    return path.read_text(encoding="utf-8")