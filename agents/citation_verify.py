"""citation_verify agent (Phase 4 bonus)."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from retrieval.fetch import read_cached_page
from schemas.report import CitationCheck, ReportSection

_MIN_MATCH_RATIO = 0.55
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _best_snippet_match(claim: str, page_text: str) -> tuple[bool, str | None, float]:
    """Fuzzy match claim against page text; return verified, snippet, ratio."""
    claim_norm = _normalize(claim)
    if not claim_norm:
        return False, None, 0.0

    page_norm = _normalize(page_text)
    if claim_norm in page_norm:
        start = page_norm.find(claim_norm)
        snippet = page_text[max(0, start - 20) : start + len(claim) + 40]
        return True, snippet.strip()[:300], 1.0

    best_ratio = 0.0
    best_snippet: str | None = None
    window = max(40, len(claim) * 2)
    for sentence in _SENTENCE_SPLIT.split(page_text):
        sent = sentence.strip()
        if len(sent) < 20:
            continue
        ratio = SequenceMatcher(None, claim_norm, _normalize(sent)).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_snippet = sent[:300]

    if best_ratio >= _MIN_MATCH_RATIO:
        return True, best_snippet, best_ratio

    # Sliding window on full text for short claims
    if len(claim_norm) < 120 and len(page_norm) > len(claim_norm):
        step = max(10, len(claim_norm) // 4)
        for i in range(0, len(page_norm) - len(claim_norm) + 1, step):
            window_text = page_norm[i : i + len(claim_norm) + 40]
            ratio = SequenceMatcher(None, claim_norm, window_text).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_snippet = page_text[i : i + 200]

    verified = best_ratio >= _MIN_MATCH_RATIO
    return verified, best_snippet, best_ratio


def _claims_from_section(section: ReportSection) -> list[tuple[str, str]]:
    """Derive (claim_text, source_url) pairs from section citations."""
    urls = section.citations or []
    if not urls:
        return []

    sentences = _SENTENCE_SPLIT.split(section.markdown_body)
    cited = [s for s in sentences if re.search(r"\[\^\d+\]", s)]
    pairs: list[tuple[str, str]] = []

    for i, url in enumerate(urls):
        if i < len(cited):
            claim = re.sub(r"\[\^\d+\]", "", cited[i]).strip()
        elif sentences:
            claim = sentences[0].strip()
        else:
            claim = section.title
        pairs.append((claim[:400], url))

    return pairs


def verify_citation(
    claim: str,
    source_url: str,
    run_id: str,
) -> CitationCheck:
    """Verify one claim against cached page text for the run."""
    page = read_cached_page(run_id, source_url)
    if page is None or not page.text.strip():
        return CitationCheck(
            claim=claim,
            source_url=source_url,
            verified=False,
            snippet=None,
        )

    verified, snippet, _ratio = _best_snippet_match(claim, page.text)
    return CitationCheck(
        claim=claim,
        source_url=source_url,
        verified=verified,
        snippet=snippet,
    )


def verify_section_citations(
    section: ReportSection,
    run_id: str,
) -> ReportSection:
    """Verify all citations in a section and attach CitationCheck results."""
    checks: list[CitationCheck] = []
    seen: set[tuple[str, str]] = set()

    for claim, url in _claims_from_section(section):
        key = (claim[:80], url)
        if key in seen:
            continue
        seen.add(key)
        checks.append(verify_citation(claim, url, run_id))

    return section.model_copy(update={"verified_citations": checks})


def citation_quality_penalty(section: ReportSection) -> float:
    """Return 0-10 citation quality score from verification results."""
    checks = section.verified_citations
    if not checks:
        return 7.0
    verified_count = sum(1 for c in checks if c.verified)
    ratio = verified_count / len(checks)
    return round(10.0 * ratio, 1)
