"""Final report assembly and markdown rendering (Phase 6)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from schemas.conflict import ConflictResolution
from schemas.evaluation import RunEvaluation, SectionScore
from schemas.report import FinalReport, ReportSection
from schemas.task import Task, TaskDAG

OUTPUTS_DIR = Path("./outputs")

_REQUIRED_HEADINGS = (
    "# Executive Summary",
    "# Research Findings",
    "# Conflict Resolutions",
    "# Quality Evaluation",
    "# Confidence Scores",
    "# Bibliography",
)


def build_final_report(
    query: str,
    sections: list[ReportSection],
    resolutions: list[ConflictResolution],
    evaluation: RunEvaluation,
    tasks: list[Task] | None = None,
) -> FinalReport:
    """Assemble FinalReport with stable section order and sorted bibliography."""
    ordered = order_sections_by_task_dag(sections, tasks or [])
    bibliography = collect_bibliography(ordered)
    executive = build_executive_summary(query, ordered, evaluation)
    return FinalReport(
        executive_summary=executive,
        sections=ordered,
        conflict_resolutions=resolutions,
        evaluation=evaluation,
        bibliography=bibliography,
    )


def order_sections_by_task_dag(
    sections: list[ReportSection], tasks: list[Task]
) -> list[ReportSection]:
    """Order report sections by topological task order for reproducibility."""
    if not tasks:
        return list(sections)
    try:
        dag = TaskDAG(query=".", tasks=tasks)
        order_ids = dag.topological_order()
        title_by_id = {t.id: t.title for t in tasks}
        order_titles = [title_by_id[tid] for tid in order_ids]
        by_title = {s.title: s for s in sections}
        ordered = [by_title[t] for t in order_titles if t in by_title]
        for section in sections:
            if section not in ordered:
                ordered.append(section)
        return ordered
    except ValueError:
        return list(sections)


def collect_bibliography(sections: list[ReportSection]) -> list[str]:
    """Unique citation URLs from all sections, sorted for stable bibliography."""
    urls: set[str] = set()
    for section in sections:
        urls.update(section.citations)
    return sorted(urls)


def build_executive_summary(
    query: str, sections: list[ReportSection], evaluation: RunEvaluation
) -> str:
    highlights: list[str] = []
    for section in sections[:5]:
        snippet = _section_snippet(section.markdown_body)
        highlights.append(f"- **{section.title}:** {snippet}")
    score_line = (
        f"Aggregate quality score: **{evaluation.aggregate:.2f}/10** "
        f"({'passed' if evaluation.passed else 'below threshold'})."
    )
    body = "\n".join(highlights) if highlights else "_No sections synthesized._"
    return (
        f"This report addresses: *{query}*\n\n"
        f"{score_line}\n\n"
        f"### Key findings\n\n{body}"
    )


def _section_snippet(markdown_body: str, max_len: int = 240) -> str:
    for line in markdown_body.strip().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        return stripped[:max_len]
    return "_No summary available._"


def render_report_markdown(
    report: FinalReport,
    *,
    tasks: list[Task] | None = None,
) -> str:
    """Render FinalReport to the submission markdown structure."""
    section_labels = _section_label_map(tasks or [], report.sections)
    parts: list[str] = [
        "# Executive Summary",
        "",
        report.executive_summary,
        "",
        "# Research Findings",
        "",
    ]

    for section in report.sections:
        parts.append(f"## {section.title}")
        parts.append("")
        parts.append(section.markdown_body)
        parts.append("")
        if section.verified_citations:
            parts.extend(_render_citation_verification(section))

    parts.extend(["# Conflict Resolutions", ""])
    if report.conflict_resolutions:
        parts.extend(_render_conflict_resolutions(report.conflict_resolutions))
    else:
        parts.append("_No conflicts were detected during this run._")
    parts.append("")

    parts.extend(["# Quality Evaluation", ""])
    parts.append(_evaluation_table(report.evaluation, section_labels))
    failure_notes = _failure_reasons_block(report.evaluation, section_labels)
    if failure_notes:
        parts.append("")
        parts.append(failure_notes)
    parts.append("")

    parts.extend(["# Confidence Scores", ""])
    for section in report.sections:
        parts.append(
            f"- **{section.title}:** "
            f"section_confidence={section.section_confidence:.2f} "
            f"({section.section_confidence * 100:.0f}%)"
        )
    parts.append("")

    parts.extend(["# Bibliography", ""])
    if report.bibliography:
        for index, url in enumerate(report.bibliography, start=1):
            parts.append(f"{index}. {url}")
    else:
        parts.append("_No citations recorded._")
    parts.append("")

    return "\n".join(parts)


def _render_citation_verification(section: ReportSection) -> list[str]:
    lines = ["### Citation verification", ""]
    for check in section.verified_citations:
        status = "verified" if check.verified else "unverified"
        claim_preview = check.claim[:120] + ("..." if len(check.claim) > 120 else "")
        lines.append(f"- **[{status}]** {check.source_url}")
        lines.append(f"  - Claim: {claim_preview}")
        if check.snippet:
            snippet = check.snippet[:160] + ("..." if len(check.snippet) > 160 else "")
            lines.append(f"  - Snippet: _{snippet}_")
    lines.append("")
    return lines


def _render_conflict_resolutions(resolutions: list[ConflictResolution]) -> list[str]:
    lines: list[str] = []
    for resolution in resolutions:
        winner_label = {
            "a": "Claim A",
            "b": "Claim B",
            "tie": "Tie (present both views)",
        }[resolution.winner]
        lines.append(f"## {resolution.conflict_id}")
        lines.append("")
        lines.append(f"**Winner:** {winner_label} (confidence={resolution.confidence:.2f})")
        lines.append("")
        lines.append(f"**Claim A** ({resolution.claim_a.source_url}):")
        lines.append(f"> {resolution.claim_a.text}")
        lines.append("")
        lines.append(f"**Claim B** ({resolution.claim_b.source_url}):")
        lines.append(f"> {resolution.claim_b.text}")
        lines.append("")
        lines.append(f"**Reasoning:** {resolution.reasoning}")
        if resolution.criteria_scores:
            lines.append("")
            lines.append("| Criterion | Score (A − B) |")
            lines.append("|-----------|---------------|")
            for name, score in sorted(resolution.criteria_scores.items()):
                lines.append(f"| {name} | {score:+.1f} |")
        lines.append("")
    return lines


def _section_label_map(
    tasks: list[Task], sections: list[ReportSection]
) -> dict[str, str]:
    """Map evaluator section_id (task id or title) to display title."""
    labels: dict[str, str] = {}
    for task in tasks:
        labels[task.id] = task.title
        labels[task.title] = task.title
    for section in sections:
        labels[section.title] = section.title
    return labels


def _resolve_section_label(section_id: str, labels: dict[str, str]) -> str:
    return labels.get(section_id, section_id)


def _evaluation_table(
    evaluation: RunEvaluation, section_labels: dict[str, str]
) -> str:
    lines = [
        "| Section | Grounding | Coverage | Coherence | Citations | Overall |",
        "|---------|-----------|----------|-----------|-----------|---------|",
    ]
    for score in evaluation.section_scores:
        label = _resolve_section_label(score.section_id, section_labels)
        lines.append(
            f"| {label} | {score.factual_grounding:.1f} | {score.coverage:.1f} | "
            f"{score.coherence:.1f} | {score.citation_quality:.1f} | {score.overall:.1f} |"
        )
    lines.append(
        f"\n**Aggregate:** {evaluation.aggregate:.2f} — "
        f"passed={evaluation.passed}"
    )
    return "\n".join(lines)


def _failure_reasons_block(
    evaluation: RunEvaluation, section_labels: dict[str, str]
) -> str:
    blocks: list[str] = []
    for score in evaluation.section_scores:
        if not score.failure_reasons:
            continue
        label = _resolve_section_label(score.section_id, section_labels)
        reasons = "; ".join(score.failure_reasons)
        blocks.append(f"- **{label}:** {reasons}")
    if not blocks:
        return ""
    return "### Failure reasons\n\n" + "\n".join(blocks)


def write_run_outputs(
    run_id: str,
    report: FinalReport,
    *,
    outputs_dir: Path | None = None,
    tasks: list[Task] | None = None,
    query: str | None = None,
    termination_reason: str | None = None,
) -> tuple[Path, Path]:
    """Write report.md and evaluation.json under outputs/{run_id}/."""
    run_dir = (outputs_dir or OUTPUTS_DIR) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "report.md"
    eval_path = run_dir / "evaluation.json"

    report_path.write_text(
        render_report_markdown(report, tasks=tasks),
        encoding="utf-8",
    )
    eval_payload = _evaluation_json_payload(
        report.evaluation,
        run_id=run_id,
        query=query,
        termination_reason=termination_reason,
    )
    eval_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    return report_path, eval_path


def _evaluation_json_payload(
    evaluation: RunEvaluation,
    *,
    run_id: str | None = None,
    query: str | None = None,
    termination_reason: str | None = None,
) -> dict:
    """Serialize evaluation for outputs/{run_id}/evaluation.json."""
    payload: dict = {"evaluation": evaluation.model_dump()}
    if run_id is not None:
        payload["run_id"] = run_id
    if query is not None:
        payload["query"] = query
    if termination_reason:
        payload["termination_reason"] = termination_reason
    return payload


def build_dry_run_report(query: str) -> FinalReport:
    """Minimal report for ``--dry-run`` using the same structure as a full run."""
    section = ReportSection(
        title="Dry run",
        markdown_body=(
            "_No research was executed. Configure API keys and re-run without "
            "`--dry-run` to generate a full report._"
        ),
        citations=[],
        section_confidence=0.0,
    )
    evaluation = RunEvaluation(
        section_scores=[
            SectionScore(
                section_id="dry",
                factual_grounding=0.0,
                coverage=0.0,
                coherence=0.0,
                citation_quality=0.0,
                overall=0.0,
                failure_reasons=["dry_run"],
            )
        ],
        aggregate=0.0,
        passed=False,
    )
    return build_final_report(query, [section], [], evaluation, tasks=None)


def assert_report_structure(markdown: str) -> None:
    """Validate required Phase 6 headings exist (for tests)."""
    for heading in _REQUIRED_HEADINGS:
        if heading not in markdown:
            raise ValueError(f"missing required heading: {heading!r}")


def footnote_urls_in_body(markdown_body: str, bibliography: list[str]) -> list[str]:
    """Resolve [^n] footnotes in a section body against a local bibliography list."""
    refs = sorted(int(m.group(1)) for m in re.finditer(r"\[\^(\d+)\]", markdown_body))
    return [bibliography[i - 1] for i in refs if 0 < i <= len(bibliography)]
