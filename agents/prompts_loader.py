"""Load agent system prompts from aria/agents/prompts/."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@lru_cache(maxsize=32)
def load_prompt(name: str) -> str:
    """Return the text of prompts/{name}.txt (without .txt extension)."""
    path = _PROMPTS_DIR / f"{name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"agent prompt not found: {path}")
    return path.read_text(encoding="utf-8").strip()
