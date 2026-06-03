"""Phase 3 retrieval stack tests (no live API keys required)."""

from __future__ import annotations

import numpy as np
import pytest
import respx
from httpx import Response

from retrieval.chunking import chunk_text, content_fingerprint, estimate_tokens
from retrieval.fetch import extract_main_text, fetch_page
from retrieval.hyde import build_search_queries
from retrieval.pipeline import PipelineConfig, run_retrieval_pipeline
from retrieval.reranker import retrieval_confidence_from_scores
from retrieval.search import SearchHit, clamp_query, normalize_url
from schemas.retrieval import RetrievalRequest
from schemas.task import Task


def _task(**kwargs) -> Task:
    defaults = {
        "id": "t1",
        "title": "Attention Bottlenecks",
        "description": "How self-attention limits long-context transformer reasoning.",
    }
    defaults.update(kwargs)
    return Task(**defaults)


class _MockReranker:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(len(p[1])) for p in pairs]


def _fake_encode(texts: list[str], **kwargs) -> np.ndarray:
    dim = 16
    rows = []
    for text in texts:
        vec = np.zeros(dim, dtype=np.float32)
        for i, ch in enumerate(text[:dim]):
            vec[i % dim] += ord(ch) / 1000.0
        rows.append(vec)
    arr = np.stack(rows)
    import faiss

    faiss.normalize_L2(arr)
    return arr


@pytest.fixture(autouse=True)
def patch_embeddings(monkeypatch):
    monkeypatch.setattr("retrieval.embeddings.encode_texts", _fake_encode)


def test_clamp_query_respects_tavily_limit():
    long = "word " * 200
    assert len(clamp_query(long)) <= 400
    assert clamp_query(long).endswith("word")
    assert clamp_query("short query") == "short query"


def test_build_search_queries_clamps_long_hyde():
    hyde = "sentence. " * 80
    qs = build_search_queries("attention bottlenecks", hyde)
    assert all(len(q) <= 400 for q in qs)
    assert len(qs) <= 3


def test_normalize_url_strips_fragment_and_trailing_slash():
    assert normalize_url("https://Example.com/path/") == normalize_url(
        "https://example.com/path"
    )
    assert normalize_url("https://a.com/x#section") == "https://a.com/x"


def test_build_search_queries_up_to_three():
    qs = build_search_queries("attention limits", "Transformers scale quadratically.")
    assert qs[0] == "attention limits"
    assert len(qs) == 3
    assert "attention limits" in qs[2]


def test_build_search_queries_without_hyde():
    assert build_search_queries("only original", None) == ["only original"]


def test_chunking_overlap_and_metadata():
    text = "word " * 3000
    chunks = chunk_text(
        text,
        source_url="https://example.com/paper",
        source_title="Paper",
        task_id="t1",
        chunk_tokens=128,
        overlap_tokens=16,
    )
    assert len(chunks) >= 2
    assert chunks[0].source_url == "https://example.com/paper"
    assert chunks[0].char_start >= 0
    assert chunks[0].token_count >= 1
    assert chunks[0].chunk_id


def test_content_fingerprint_dedupes_same_body():
    a = content_fingerprint("https://x.com", "same text")
    b = content_fingerprint("https://x.com/", "same text")
    c = content_fingerprint("https://x.com", "other")
    assert a == b
    assert a != c


def test_retrieval_confidence_sigmoid_gap():
    high = retrieval_confidence_from_scores([5.0, 1.0])
    low = retrieval_confidence_from_scores([1.0, 0.9])
    assert high > low
    assert 0.0 <= low <= 10.0


def test_extract_main_text_strips_boilerplate():
    html = """
    <html><head><title>Attention Paper</title></head>
    <body><nav>Menu</nav><article><p>Attention scales quadratically with sequence length.</p></article>
    <footer>Footer</footer></body></html>
    """
    title, text = extract_main_text(html)
    assert title == "Attention Paper"
    assert "quadratically" in text
    assert "Menu" not in text
    assert "Footer" not in text


@respx.mock
def test_fetch_page_caches_under_run_id(tmp_path, monkeypatch):
    monkeypatch.setenv("ARIA_OUTPUTS_DIR", str(tmp_path))
    url = "https://example.com/attention"
    respx.get(url).mock(
        return_value=Response(
            200,
            text="<html><title>T</title><body><p>Cached attention bottleneck analysis.</p></body></html>",
        )
    )
    page1 = fetch_page(url, "run-cache")
    assert "attention bottleneck" in page1.text
    assert page1.cache_path

    respx.get(url).mock(side_effect=AssertionError("should use cache"))
    page2 = fetch_page(url, "run-cache")
    assert page2.from_cache
    assert page2.text == page1.text


def test_pipeline_returns_evidence_chunks(monkeypatch):
    task = _task()
    request = RetrievalRequest(task=task, budget_tokens=8000, avoid_urls=[])

    hits = [
        SearchHit(
            url="https://arxiv.org/abs/attention",
            title="Attention",
            snippet="Self-attention has quadratic cost in sequence length for transformers.",
        ),
        SearchHit(
            url="https://research.example/long-context",
            title="Long Context",
            snippet="Sparse attention patterns reduce memory bottlenecks in long documents.",
        ),
    ]

    def fake_search(query: str, num: int = 5, **kwargs):
        return hits[:num]

    def fake_fetch(url: str, run_id: str | None = None, **kwargs):
        from retrieval.fetch import FetchedPage

        if "arxiv" in url:
            body = (
                "Transformer self-attention computes pairwise interactions between tokens. "
                "For sequence length N, memory and compute scale as O(N^2), creating "
                "attention bottlenecks for long-context reasoning tasks."
            )
        else:
            body = (
                "Recent architectures use sliding windows, linear attention, and recurrence "
                "to mitigate bottlenecks when processing very long inputs."
            )
        return FetchedPage(url=url, title="Doc", text=body)

    class FakeLLM:
        def complete_text(self, system, user, **kwargs):
            return "Transformers face quadratic attention cost limiting long context."

    result = run_retrieval_pipeline(
        request,
        PipelineConfig(run_id="test-run", max_urls=3, allow_iterative=False),
        llm=FakeLLM(),
        search_fn=fake_search,
        fetch_fn=fake_fetch,
        hyde_fn=lambda t, llm: "HyDE passage about attention complexity.",
        reranker=_MockReranker(),
    )

    assert result.task_id == "t1"
    assert result.hyde_hypothesis
    assert len(result.chunks) > 0
    chunk = result.chunks[0]
    assert chunk.task_id == "t1"
    assert chunk.text
    assert chunk.source_url
    assert chunk.rerank_score != 0.0 or chunk.embedding_score >= 0.0


def test_pipeline_iterative_search_when_low_confidence(monkeypatch):
    task = _task()
    request = RetrievalRequest(task=task, budget_tokens=8000)
    calls: list[str] = []

    def fake_search(query: str, num: int = 5, **kwargs):
        calls.append(query)
        return [
            SearchHit(
                url=f"https://example.com/{len(calls)}",
                title="T",
                snippet="Short.",
            )
        ]

    def fake_fetch(url: str, run_id: str | None = None, **kwargs):
        from retrieval.fetch import FetchedPage

        return FetchedPage(url=url, title="T", text="Brief text only.")

    class FakeLLM:
        def complete_text(self, system, user, **kwargs):
            if "missing" in user.lower() or "Evidence" in user:
                return "sparse attention long context benchmarks"
            return "HyDE text"

    monkeypatch.setattr(
        "retrieval.pipeline.retrieval_confidence_from_scores",
        lambda scores: 3.0,
    )

    run_retrieval_pipeline(
        request,
        PipelineConfig(run_id="iter-run", max_urls=5, allow_iterative=True),
        llm=FakeLLM(),
        search_fn=fake_search,
        fetch_fn=fake_fetch,
        hyde_fn=lambda t, llm: "hyde",
        sub_query_fn=lambda t, q, chunks, llm: "extra sub query",
        reranker=_MockReranker(),
    )

    assert len(calls) >= 4  # hyde queries + iterative sub-query


def test_pipeline_respects_avoid_urls():
    task = _task()
    blocked = normalize_url("https://arxiv.org/abs/attention")
    request = RetrievalRequest(
        task=task,
        budget_tokens=4000,
        avoid_urls=[blocked],
    )

    def fake_search(query: str, num: int = 5, avoid_urls=None, **kwargs):
        return [
            SearchHit(url=blocked, title="Blocked", snippet="Should skip."),
            SearchHit(
                url="https://allowed.example/doc",
                title="OK",
                snippet="Allowed content about attention efficiency and memory.",
            ),
        ]

    def fake_fetch(url: str, run_id: str | None = None, **kwargs):
        from retrieval.fetch import FetchedPage

        return FetchedPage(
            url=url,
            title="OK",
            text="Allowed content about attention efficiency and memory for long sequences.",
        )

    result = run_retrieval_pipeline(
        request,
        PipelineConfig(run_id="avoid-run", allow_iterative=False),
        search_fn=fake_search,
        fetch_fn=fake_fetch,
        reranker=_MockReranker(),
    )

    assert all(normalize_url(c.source_url) != blocked for c in result.chunks)


def test_estimate_tokens_positive():
    assert estimate_tokens("hello world") >= 1
