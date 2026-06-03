"""Groq LLM client - shared transport for all agents (OpenRouter-backed)."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

load_dotenv()

T = TypeVar("T", bound=BaseModel)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_shared_openai: OpenAI | None = None
_shared_lock = threading.Lock()
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b:nitro")
DEFAULT_MODEL_FAST = os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-120b:nitro")
LOG_DIR = Path(os.getenv("ARIA_LOG_DIR", "./outputs/logs"))

# OpenRouter reasoning (https://openrouter.ai/docs/guides/reasoning)
_REASONING_EXTRA: dict[str, Any] = {"reasoning": {"enabled": True}}


def _llm_api_key() -> str | None:
    return os.getenv("OPENROUTER_API_KEY") or os.getenv("GROQ_API_KEY")


def _llm_base_url() -> str:
    return (
        os.getenv("OPENROUTER_BASE_URL")
        or os.getenv("GROQ_BASE_URL")
        or DEFAULT_BASE_URL
    ).strip()


def _shared_openai_client() -> OpenAI:
    """One httpx connection pool for the process (avoids FD exhaustion on long runs)."""
    global _shared_openai
    with _shared_lock:
        if _shared_openai is None:
            key = _llm_api_key()
            if not key:
                raise ValueError(
                    "OPENROUTER_API_KEY is not set. Copy .env.example to .env or export the variable."
                )
            _shared_openai = OpenAI(api_key=key, base_url=_llm_base_url())
        return _shared_openai


def shutdown_shared_llm_client() -> None:
    """Release the shared OpenAI/httpx client (e.g. on API server shutdown)."""
    global _shared_openai
    with _shared_lock:
        if _shared_openai is not None:
            _shared_openai.close()
            _shared_openai = None


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (chars / 4)."""
    return max(1, len(text) // 4)


def _schema_hint(schema: type[BaseModel]) -> str:
    return json.dumps(schema.model_json_schema(), indent=2)


class GroqClient:
    """OpenAI-compatible client with JSON + text completion and run logging."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        agent_name: str = "default",
        api_key: str | None = None,
        fast: bool = False,
    ) -> None:
        key = api_key or _llm_api_key()
        if not key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Copy .env.example to .env or export the variable."
            )
        self._client = _shared_openai_client()
        self.run_id = run_id or "no-run"
        self.agent_name = agent_name
        self.default_model = DEFAULT_MODEL_FAST if fast else DEFAULT_MODEL
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    def _log_call(
        self,
        *,
        model: str,
        kind: str,
        prompt_tokens: int,
        completion_tokens: int,
        extra: dict | None = None,
    ) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "agent_name": self.agent_name,
            "model": model,
            "kind": kind,
            "prompt_tokens_est": prompt_tokens,
            "completion_tokens_est": completion_tokens,
            **(extra or {}),
        }
        log_path = LOG_DIR / f"{self.run_id}.jsonl"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    @retry(
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _chat_create(self, **kwargs: Any):
        return self._client.chat.completions.create(
            extra_body=_REASONING_EXTRA,
            **kwargs,
        )

    def complete_json(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        model: str | None = None,
    ) -> T:
        """Structured completion via JSON mode + Pydantic validation (one retry on parse failure)."""
        model = model or self.default_model
        schema_instruction = (
            f"Respond with a single JSON object matching this JSON Schema:\n{_schema_hint(schema)}"
        )
        messages = [
            {"role": "system", "content": f"{system}\n\n{schema_instruction}"},
            {"role": "user", "content": user},
        ]
        prompt_est = _estimate_tokens(system + user + schema_instruction)
        last_error: Exception | None = None

        for attempt in range(2):
            try:
                response = self._chat_create(
                    model=model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.2,
                )
                raw = response.choices[0].message.content or "{}"
                completion_est = _estimate_tokens(raw)
                self._log_call(
                    model=model,
                    kind="complete_json",
                    prompt_tokens=prompt_est,
                    completion_tokens=completion_est,
                    extra={"schema": schema.__name__, "attempt": attempt + 1},
                )
                return schema.model_validate_json(raw)
            except (ValidationError, json.JSONDecodeError) as exc:
                last_error = exc
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response was invalid: {exc}. "
                            "Return only valid JSON matching the schema."
                        ),
                    }
                )

        assert last_error is not None
        raise last_error

    @retry(
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def complete_text(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        temperature: float = 0.4,
    ) -> str:
        """Free-form text completion (e.g. markdown synthesis sections)."""
        model = model or self.default_model
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt_est = _estimate_tokens(system + user)
        response = self._chat_create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        text = response.choices[0].message.content or ""
        self._log_call(
            model=model,
            kind="complete_text",
            prompt_tokens=prompt_est,
            completion_tokens=_estimate_tokens(text),
        )
        return text


def get_groq_client(
    *,
    run_id: str | None = None,
    agent_name: str = "default",
    fast: bool = False,
) -> GroqClient:
    """Factory for agent-scoped Groq clients."""
    return GroqClient(run_id=run_id, agent_name=agent_name, fast=fast)
