"""Page fetch and boilerplate stripping (Phase 3)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from retrieval.search import normalize_url

DEFAULT_TIMEOUT = float(os.getenv("ARIA_FETCH_TIMEOUT", "30"))
DEFAULT_MAX_BYTES = int(os.getenv("ARIA_FETCH_MAX_BYTES", "2000000"))
OUTPUTS_DIR = Path(os.getenv("ARIA_OUTPUTS_DIR", "./outputs"))

_BOILERPLATE_TAGS = frozenset(
    {
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside",
        "noscript",
        "iframe",
        "form",
        "svg",
    }
)

_USER_AGENT = (
    "Mozilla/5.0 (compatible; ARIA-ResearchBot/0.1; +https://github.com/aria-research)"
)


class FetchedPage(BaseModel):
    """Extracted page text with provenance."""

    url: str
    title: str = ""
    text: str = Field(..., min_length=1)
    cache_path: str | None = None
    from_cache: bool = False


def _cache_path(run_id: str, url: str) -> Path:
    digest = hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()[:16]
    return OUTPUTS_DIR / run_id / "cache" / f"{digest}.txt"


def _write_cache(path: Path, *, url: str, title: str, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# url: {url}\n# title: {title}\n\n{text}",
        encoding="utf-8",
    )


def _read_cache(path: Path) -> FetchedPage | None:
    if not path.is_file():
        return None
    raw = path.read_text(encoding="utf-8", errors="replace")
    url = ""
    title = ""
    body_lines: list[str] = []
    in_body = False
    for line in raw.splitlines():
        if not in_body:
            if line.startswith("# url:"):
                url = line.split(":", 1)[1].strip()
            elif line.startswith("# title:"):
                title = line.split(":", 1)[1].strip()
            elif line.strip() == "" and url:
                in_body = True
            continue
        body_lines.append(line)
    text = "\n".join(body_lines).strip()
    if not text:
        return None
    return FetchedPage(
        url=url or "",
        title=title,
        text=text,
        cache_path=str(path),
        from_cache=True,
    )


def extract_main_text(html: str, *, page_url: str = "") -> tuple[str, str]:
    """Strip boilerplate and return (title, plain text)."""
    soup = BeautifulSoup(html, "lxml")
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    for tag_name in _BOILERPLATE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    root = (
        soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )
    text = root.get_text(separator="\n", strip=True)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    cleaned = "\n\n".join(lines)
    if not cleaned and page_url:
        cleaned = soup.get_text(separator="\n", strip=True)
    return title, cleaned


@retry(
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def _http_get(url: str, *, timeout: float, max_bytes: int) -> str:
    headers = {"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
    with httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers=headers,
    ) as client:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    break
                chunks.append(chunk)
            return b"".join(chunks).decode("utf-8", errors="replace")


def fetch_page(
    url: str,
    run_id: str | None = None,
    *,
    timeout: float | None = None,
    max_bytes: int | None = None,
    use_cache: bool = True,
) -> FetchedPage:
    """
    Fetch a URL, extract readable text, and optionally cache under outputs/{run_id}/cache/.
    """
    normalized = normalize_url(url)
    timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
    max_bytes = max_bytes if max_bytes is not None else DEFAULT_MAX_BYTES

    cache_file: Path | None = None
    if run_id and use_cache:
        cache_file = _cache_path(run_id, normalized)
        cached = _read_cache(cache_file)
        if cached is not None:
            from streaming.progress import log

            log(f"Fetch cache hit: {normalized[:72]}...")
            cached.url = normalized
            return cached

    from streaming.progress import log

    log(f"Fetching URL: {normalized[:72]}...")
    html = _http_get(normalized, timeout=timeout, max_bytes=max_bytes)
    title, text = extract_main_text(html, page_url=normalized)
    if not text.strip():
        raise ValueError(f"No extractable text from {normalized}")

    page = FetchedPage(url=normalized, title=title, text=text)
    if run_id and use_cache and cache_file is not None:
        _write_cache(cache_file, url=normalized, title=title, text=text)
        page.cache_path = str(cache_file)
    log(f"Fetched {len(text):,} chars from {normalized[:60]}...")
    return page


def read_cached_page(run_id: str, url: str) -> FetchedPage | None:
    """Load a previously cached page for citation verification."""
    return _read_cache(_cache_path(run_id, url))
