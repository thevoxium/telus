"""Tavily web search - https://docs.tavily.com/documentation/api-reference/endpoint/search"""

from __future__ import annotations

import os
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from tavily import TavilyClient

load_dotenv()

DEFAULT_SEARCH_DEPTH = os.getenv("TAVILY_SEARCH_DEPTH", "basic")
# Tavily API limit: https://docs.tavily.com/documentation/api-reference/endpoint/search
MAX_QUERY_LENGTH = int(os.getenv("TAVILY_MAX_QUERY_LENGTH", "400"))


def clamp_query(query: str, max_length: int | None = None) -> str:
    """Normalize whitespace and truncate to Tavily's max query length."""
    limit = max_length if max_length is not None else MAX_QUERY_LENGTH
    cleaned = " ".join(query.split())
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[: limit - 1].rsplit(" ", 1)[0]
    return cut if cut else cleaned[:limit]


class SearchHit(BaseModel):
    """Normalized web search result."""

    url: str
    title: str
    snippet: str = Field(description="Content snippet from Tavily result")
    score: float = 0.0


def normalize_url(url: str) -> str:
    """Normalize URL for deduplication (strip fragment, trailing slash)."""
    parsed = urlparse(url.strip())
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme, parsed.netloc.lower(), path, "", "", ""))


def search_web(
    query: str,
    num: int = 5,
    *,
    avoid_urls: list[str] | None = None,
    search_depth: str | None = None,
) -> list[SearchHit]:
    """
    Search the web via Tavily Search API.

    See: https://docs.tavily.com/documentation/api-reference/endpoint/search
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is not set. Copy .env.example to .env or export the variable."
        )

    from streaming.progress import log

    client = TavilyClient(api_key=api_key)
    max_results = max(1, min(num, 20))
    tavily_query = clamp_query(query)
    log(f"Tavily search ({max_results} results): {tavily_query[:70]}...")
    response = client.search(
        query=tavily_query,
        max_results=max_results,
        search_depth=search_depth or DEFAULT_SEARCH_DEPTH,
    )

    blocked = {normalize_url(u) for u in (avoid_urls or [])}
    hits: list[SearchHit] = []
    for item in response.get("results", []):
        raw_url = item.get("url") or ""
        if not raw_url:
            continue
        url = normalize_url(raw_url)
        if url in blocked:
            continue
        hits.append(
            SearchHit(
                url=url,
                title=item.get("title") or "",
                snippet=item.get("content") or "",
                score=float(item.get("score") or 0.0),
            )
        )
        if len(hits) >= num:
            break
    log(f"Tavily returned {len(hits)} hit(s) for: {tavily_query[:50]}...")
    return hits
