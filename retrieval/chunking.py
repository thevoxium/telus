"""Recursive document chunking (Phase 3)."""

from __future__ import annotations

import hashlib
import re
from typing import Iterator

from pydantic import BaseModel, Field

DEFAULT_CHUNK_TOKENS = 512
DEFAULT_OVERLAP_TOKENS = 64

_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


def estimate_tokens(text: str) -> int:
    """Approximate token count (tiktoken if available, else chars/4)."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


class DocumentChunk(BaseModel):
    """Chunk with citation-mapping metadata."""

    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    source_title: str = ""
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    token_count: int = Field(ge=1)
    chunk_index: int = Field(ge=0)


def _make_chunk_id(source_url: str, char_start: int, char_end: int) -> str:
    raw = f"{source_url}:{char_start}:{char_end}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _split_text(text: str, max_tokens: int) -> list[str]:
    """Recursively split text into segments under max_tokens."""
    if estimate_tokens(text) <= max_tokens:
        return [text] if text.strip() else []

    for sep in _SEPARATORS:
        if not sep:
            # Character-level fallback
            approx_chars = max_tokens * 4
            return [
                text[i : i + approx_chars]
                for i in range(0, len(text), approx_chars)
                if text[i : i + approx_chars].strip()
            ]
        parts = text.split(sep) if sep != ". " else re.split(r"(?<=\.)\s+", text)
        if len(parts) == 1:
            continue

        segments: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for part in parts:
            piece = part if sep == "" else part + (sep.rstrip() if sep != ". " else "")
            piece_tokens = estimate_tokens(piece)
            if current_tokens + piece_tokens > max_tokens and current:
                segments.append("".join(current).strip())
                current = [piece]
                current_tokens = piece_tokens
            else:
                current.append(piece)
                current_tokens += piece_tokens

        if current:
            segments.append("".join(current).strip())

        if len(segments) > 1:
            out: list[str] = []
            for seg in segments:
                out.extend(_split_text(seg, max_tokens))
            return [s for s in out if s.strip()]
    return [text]


def _overlap_tail(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    words = text.split()
    approx_words = max(1, overlap_tokens)
    tail = " ".join(words[-approx_words:])
    while tail and estimate_tokens(tail) > overlap_tokens:
        tail = " ".join(tail.split()[1:])
    return tail


def iter_chunks(
    text: str,
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> Iterator[tuple[str, int, int]]:
    """Yield (chunk_text, char_start, char_end) with recursive splits and overlap."""
    if not text.strip():
        return

    segments = _split_text(text, chunk_tokens)
    char_cursor = 0
    prev_tail = ""

    for seg in segments:
        if not seg.strip():
            continue
        # Locate segment in original text for stable offsets
        idx = text.find(seg, char_cursor)
        if idx < 0:
            idx = char_cursor
        char_start = idx
        char_end = idx + len(seg)
        char_cursor = char_end

        combined = f"{prev_tail} {seg}".strip() if prev_tail else seg
        yield combined, char_start, char_end
        prev_tail = _overlap_tail(combined, overlap_tokens)


def chunk_text(
    text: str,
    *,
    source_url: str,
    source_title: str = "",
    task_id: str,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[DocumentChunk]:
    """Split document text into overlapping chunks with citation metadata."""
    chunks: list[DocumentChunk] = []
    for index, (body, char_start, char_end) in enumerate(
        iter_chunks(
            text,
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
        )
    ):
        if not body.strip():
            continue
        chunks.append(
            DocumentChunk(
                chunk_id=_make_chunk_id(source_url, char_start, char_end),
                text=body.strip(),
                source_url=source_url,
                source_title=source_title,
                char_start=char_start,
                char_end=char_end,
                token_count=estimate_tokens(body),
                chunk_index=index,
            )
        )
    return chunks


def content_fingerprint(url: str, text: str) -> str:
    """Stable dedupe key for URL + chunk body (Phase 3 iterative merge)."""
    from retrieval.search import normalize_url

    payload = f"{normalize_url(url)}\n{text.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
