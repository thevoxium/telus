"""Phase 0 bootstrap smoke tests."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_main_help_exits_zero():
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "ARIA" in result.stdout


def test_dry_run_without_api_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "main.py"),
            "--query",
            "test query",
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={
            **__import__("os").environ,
            "OPENROUTER_API_KEY": "",
            "GROQ_API_KEY": "",
            "TAVILY_API_KEY": "",
        },
    )
    assert result.returncode == 0, result.stderr
    assert "run_id=" in result.stdout
    assert "[dry-run]" in result.stdout


def test_groq_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    from llm.groq_client import GroqClient

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        GroqClient(run_id="test", agent_name="test")
