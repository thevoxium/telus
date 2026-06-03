"""Shared pytest fixtures for ARIA (Phase 7)."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _skip_model_warmup_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid loading sentence-transformers/torch during unit tests."""
    monkeypatch.setenv("ARIA_SKIP_MODEL_WARMUP", "1")


@pytest.fixture(autouse=True)
def _clear_groq_key_for_unit_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent accidental live LLM calls when a test forgets to inject a mock client."""
    if "OPENROUTER_API_KEY" not in os.environ:
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-used")
