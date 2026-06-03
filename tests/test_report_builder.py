"""Tests for final report assembly (Phase 6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.report_builder import (
    assert_report_structure,
    build_dry_run_report,
    build_final_report,
    collect_bibliography,
    order_sections_by_task_dag,
    render_report_markdown,
    write_run_outputs,
)
from schemas.conflict import Claim, ConflictResolution
from schemas.evaluation import RunEvaluation, SectionScore
from schemas.report import ReportSection
from schemas.task import Task, TaskStatus


def _section(title: str, url: str | None = None) -> ReportSection:
    citations = [url] if url else []
    return ReportSection(
        title=title,
        markdown_body=f"Body for {title}.",
        citations=citations,
        section_confidence=0.75,
    )


def _evaluation(section_ids: list[str]) -> RunEvaluation:
    scores = [
        SectionScore(
            section_id=sid,
            factual_grounding=8.0,
            coverage=8.0,
            coherence=8.0,
            citation_quality=8.0,
            overall=8.0,
            failure_reasons=[],
        )
        for sid in section_ids
    ]
    return RunEvaluation(section_scores=scores, aggregate=8.0, passed=True)


def test_order_sections_follows_topological_dag():
    tasks = [
        Task(id="1", title="Alpha", description="a", dependencies=[]),
        Task(id="2", title="Beta", description="b", dependencies=[]),
        Task(
            id="3",
            title="Gamma",
            description="c",
            dependencies=["1", "2"],
            status=TaskStatus.COMPLETED,
        ),
    ]
    sections = [
        _section("Gamma"),
        _section("Alpha"),
        _section("Beta"),
    ]
    ordered = order_sections_by_task_dag(sections, tasks)
    assert [s.title for s in ordered] == ["Alpha", "Beta", "Gamma"]


def test_bibliography_sorted_unique():
    sections = [
        _section("A", "https://z.example.com"),
        _section("B", "https://a.example.com"),
        _section("C", "https://z.example.com"),
    ]
    bib = collect_bibliography(sections)
    assert bib == ["https://a.example.com", "https://z.example.com"]


def test_render_contains_required_headings():
    tasks = [Task(id="t1", title="Topic", description="d")]
    report = build_final_report(
        "test query",
        [_section("Topic", "https://example.com")],
        [],
        _evaluation(["t1"]),
        tasks,
    )
    md = render_report_markdown(report, tasks=tasks)
    assert_report_structure(md)
    assert "## Topic" in md
    assert "https://example.com" in md


def test_evaluation_table_uses_task_titles():
    tasks = [Task(id="t1", title="Human Title", description="d")]
    report = build_final_report(
        "q",
        [_section("Human Title")],
        [],
        _evaluation(["t1"]),
        tasks,
    )
    md = render_report_markdown(report, tasks=tasks)
    assert "| Human Title |" in md
    assert "| t1 |" not in md


def test_conflict_resolutions_section_with_criteria():
    resolution = ConflictResolution(
        conflict_id="c1",
        claim_a=Claim(
            text="Claim one",
            source_url="https://a.com",
            source_title="A",
            task_id="t1",
            evidence_chunk_id="e1",
        ),
        claim_b=Claim(
            text="Claim two",
            source_url="https://b.com",
            source_title="B",
            task_id="t1",
            evidence_chunk_id="e2",
        ),
        winner="b",
        reasoning="B has stronger benchmarks.",
        criteria_scores={"venue_tier": -2.0, "recency": 1.5},
        confidence=0.82,
    )
    report = build_final_report(
        "q",
        [_section("S")],
        [resolution],
        _evaluation(["t1"]),
    )
    md = render_report_markdown(report)
    assert "# Conflict Resolutions" in md
    assert "venue_tier" in md
    assert "Claim one" in md
    assert "Claim two" in md


def test_empty_conflicts_placeholder():
    report = build_final_report("q", [_section("S")], [], _evaluation(["s"]))
    md = render_report_markdown(report)
    assert "_No conflicts were detected" in md


def test_failure_reasons_in_report():
    evaluation = RunEvaluation(
        section_scores=[
            SectionScore(
                section_id="t1",
                factual_grounding=6.0,
                coverage=5.0,
                coherence=8.0,
                citation_quality=7.0,
                overall=6.5,
                failure_reasons=["thin evidence on benchmarks"],
            )
        ],
        aggregate=6.5,
        passed=False,
    )
    tasks = [Task(id="t1", title="Section One", description="d")]
    report = build_final_report("q", [_section("Section One")], [], evaluation, tasks)
    md = render_report_markdown(report, tasks=tasks)
    assert "### Failure reasons" in md
    assert "thin evidence on benchmarks" in md


def test_write_run_outputs_creates_files(tmp_path: Path):
    report = build_dry_run_report("dry query")
    report_path, eval_path = write_run_outputs(
        "run123",
        report,
        outputs_dir=tmp_path,
        query="dry query",
        termination_reason="dry_run",
    )
    assert report_path.exists()
    assert eval_path.exists()
    assert_report_structure(report_path.read_text(encoding="utf-8"))
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    assert payload["run_id"] == "run123"
    assert payload["query"] == "dry query"
    assert payload["termination_reason"] == "dry_run"
    assert payload["evaluation"]["aggregate"] == 0.0


def test_reproducible_section_order():
    tasks = [
        Task(id="1", title="First", description="a"),
        Task(id="2", title="Second", description="b", dependencies=["1"]),
    ]
    sections = [_section("Second"), _section("First")]
    first = order_sections_by_task_dag(sections, tasks)
    second = order_sections_by_task_dag(list(reversed(sections)), tasks)
    assert [s.title for s in first] == [s.title for s in second] == ["First", "Second"]


def test_build_dry_run_report_structure():
    report = build_dry_run_report("example question")
    md = render_report_markdown(report)
    assert_report_structure(md)
    assert "example question" in md
