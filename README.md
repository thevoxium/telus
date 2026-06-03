# ARIA ù Adaptive Research Intelligence Agent

Multi-agent research system for the [ARIA Senior AI Engineer assessment](../ARIA_Assessment_SrAIEngineer%20(2).pdf). ARIA decomposes a research question into a task DAG, retrieves evidence with HyDE + reranking, resolves conflicts with principled critique, synthesizes a cited report, evaluates quality, and replans on specific failure dimensions until a quality threshold is met or the replan budget is exhausted.

Architecture details: [design/DESIGN.md](design/DESIGN.md) (Phase 9).

---

## Setup

### 1. Virtual environment and dependencies

```bash
cd aria
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

Requires **Python 3.11+**.

### 2. Environment variables

```bash
cp .env.example .env
```

Edit `.env` and set at minimum:

| Variable | Purpose |
|----------|---------|
| `GROQ_API_KEY` | LLM calls (planner, critique, synthesis, evaluator) |
| `TAVILY_API_KEY` | Web search ([Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search)) |

Other defaults are documented in `.env.example` (`MAX_REPLAN`, `QUALITY_THRESHOLD`, embedding/reranker models, etc.).

### 3. Verify install (no API keys required)

```bash
python main.py --help
python main.py --query "smoke test" --dry-run
```

Dry-run writes stub `outputs/{run_id}/report.md` and `evaluation.json` without calling Groq, Tavily, or FAISS.

---

## Running a research query

### Single run

From the `aria/` directory:

```bash
python main.py --query "What are the current limitations of transformer-based long-context reasoning, and what architectural directions show the most promise for solving them?"
```

This is the **official sample query** from the assessment PDF. The CLI prints `run_id=...`, streams each section to stdout as it completes, and writes artifacts under `outputs/{run_id}/`:

| Output | Description |
|--------|-------------|
| `report.md` | Final markdown report |
| `report.partial.md` | Incremental sections (streaming) |
| `evaluation.json` | LLM-as-judge scores |
| `cache/` | Fetched page text for citation verification |
| `../outputs/logs/{run_id}.jsonl` | Per-call Groq logs |

From the repo parent (`telus/`):

```bash
python -m aria.main -q "Your research question"
```

### Resume a prior run

If a run was interrupted or you want to continue from SQLite + LangGraph checkpoint state:

```bash
python main.py --resume <RUN_ID>
```

`RUN_ID` is printed at the start of every run. Resume reloads tasks, partial sections, and evaluations from `ARIA_DB_PATH` (default `./outputs/aria_state.db`).

### Verbose progress

Set `ARIA_VERBOSE=1` in `.env` for step-by-step terminal logs during the pipeline.

---

## Web UI (chat interface)

A simple ChatGPT-style UI is served by FastAPI with vanilla HTML/CSS/JS.

From the `aria/` directory (with venv active and API keys configured):

```bash
pip install fastapi "uvicorn[standard]"
aria-web
```

Or:

```bash
python -m api.server
```

Open **http://127.0.0.1:8000** in your browser.

| Feature | Behavior |
|---------|----------|
| New query | `POST /api/chat` starts the full pipeline in the background |
| Live status | UI polls `GET /api/runs/{run_id}` until the run completes |
| History | Sidebar lists past runs from SQLite (`GET /api/runs`) |
| Report | Completed runs show `outputs/{run_id}/report.md` rendered as markdown |

Optional env: `ARIA_WEB_HOST`, `ARIA_WEB_PORT` (default `127.0.0.1:8000`).

---

## Architecture

```mermaid
flowchart TD
  userQuery[User query] --> mainCLI[main.py]
  mainCLI --> orch[Orchestrator / LangGraph]
  orch --> plan[PlannerAgent]
  plan --> mem[(SQLite memory)]
  plan --> budget[ContextBudgetAllocator]
  budget --> exec[execute_ready_tasks]
  exec --> ret[RetrievalAgent x N]
  ret --> tavily[Tavily search]
  ret --> faiss[FAISS per task]
  ret --> mem
  exec --> conflict[Conflict detection]
  conflict --> critique[CritiqueAgent]
  critique --> mem
  critique --> synth[SynthesisAgent]
  synth --> stream[StreamEmitter]
  stream --> verify[CitationVerificationAgent]
  verify --> eval[QualityEvaluator]
  eval --> gate{Quality gate}
  gate -->|pass| finalize[Final report]
  gate -->|fail + budget| replan[decide_replan]
  replan --> exec
  replan --> synth
  gate -->|budget exhausted| bestEffort[Best evaluation from SQLite]
  bestEffort --> finalize
  finalize --> out[outputs/run_id/report.md]
```

**LangGraph nodes** (in order): `plan` ? `allocate_budget` ? `execute_ready_tasks` ? `detect_conflicts` ? `resolve_conflicts` ? `synthesize_sections` ? `verify_citations` ? `evaluate` ? `decide_replan` ? (loop or) `finalize`.

Independent tasks in the DAG run **in parallel** (`asyncio.gather` on all `ready` tasks). Tasks with dependencies wait until prerequisites are `completed`.

---

## External tools (assessment requirement)

ARIA uses **at least three external tools** in every full pipeline run:

| Tool | Module | Role |
|------|--------|------|
| **[Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)** | `retrieval/search.py` | Web search; respects `avoid_urls` for deduplication |
| **FAISS** | `retrieval/embeddings.py` | Per-task `IndexFlatIP` on chunk embeddings; recall before CrossEncoder rerank |
| **SQLite** | `memory/sqlite_store.py` | Runs, tasks, retrievals, conflicts, evaluations, report sections; LangGraph `SqliteSaver` checkpoints |

Additional stack (not counted as separate ùtoolsù for the rubric): SentenceTransformers embeddings, CrossEncoder reranker, BeautifulSoup fetch/cache, Groq LLM via OpenAI-compatible API.

---

## Targeted replanning

Replanning is **not** a single `if score < 7: retry()`. The evaluatorùs per-section scores map to explicit actions:

| Failure signal | `ReplanAction` | Effect |
|----------------|----------------|--------|
| `coverage < 7` | `retrieve_more` | Re-run retrieval for weak sections; planner may add sub-tasks |
| `citation_quality < 7` | `regenerate_synthesis` | Re-synthesize after citation verification |
| `factual_grounding < 7` | `invoke_critique` + `retrieve_more` | Re-run conflict critique and refresh evidence |
| `coherence < 7` | `regenerate_synthesis` | Regenerate narrative only |
| `retrieval_confidence < 7` (per task) | `rewrite_query` | Regenerate HyDE / sub-query and search again |

**Termination** (`agents/orchestrator.py`):

- Stop when `evaluation.aggregate >= QUALITY_THRESHOLD` (default **7.5**), or
- Global replan `iteration >= MAX_REPLAN` (default **3**), or
- All tasks `failed` / `skipped`

On budget exhaust, the run returns the **best prior evaluation** by aggregate score from SQLite history. Per-task `retry_count` is capped at `MAX_REPLAN`; exceeded tasks are marked `failed` and the pipeline continues best-effort.

---

## Groq models and rate limits

All agents share [`llm/groq_client.py`](llm/groq_client.py) (`complete_json` / `complete_text`) with structured Pydantic outputs.

| Env var | Default model | Typical use |
|---------|---------------|-------------|
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Planner, critique, synthesis, evaluator |
| `GROQ_MODEL_FAST` | `llama-3.1-8b-instant` | Claim extraction, conflict classification |

**Developer (free) tier limits** (per model, per organization ù verify yours at [console.groq.com/settings/limits](https://console.groq.com/settings/limits)):

| Model | RPM | TPM | RPD |
|-------|-----|-----|-----|
| `llama-3.3-70b-versatile` | 30 | 12,000 | 1,000 |
| `llama-3.1-8b-instant` | 30 | 6,000 | 14,400 |

Limits are independent: a **429** can mean requests/minute, tokens/minute, or requests/day. The client retries transient errors (including 429) with exponential backoff via `tenacity`; honor `retry-after` when present.

**Practical guidance for ARIA:**

- A full run issues many LLM calls (planning, HyDE, claims, critique, synthesis, evaluation). Expect **several minutes** on the free tier; watch TPM on long sections.
- Critique runs sequentially over the conflict queue to reduce 429 bursts; retrieval stays I/O-bound and parallel.
- For production or repeated E2E validation, use the [Developer / On-Demand plan](https://console.groq.com/docs/rate-limits) for higher quotas.
- Official docs: [Rate limits](https://console.groq.com/docs/rate-limits), [Errors](https://console.groq.com/docs/errors).

Call logs: `outputs/logs/{run_id}.jsonl` (model, agent, token estimates).

---

## Tests

No live API keys required ù HTTP is mocked with `respx`, Groq with fixtures.

```bash
cd aria
pytest tests -q
```

Coverage includes replanning policy, conflict resolution, SQLite memory/dedup/resume, DAG execution order, termination/best-effort evaluation, schemas, workflow routing, and report builder.

---

## Project layout

```
agents/       planner, retrieval, critique, synthesis, evaluator, citation_verify, context_budget, orchestrator, report_builder
graph/        LangGraph state, nodes, workflow
memory/       abstract store + SQLite implementation
retrieval/    Tavily search, fetch, chunk, embeddings, FAISS, reranker, pipeline
schemas/      Pydantic contracts (task, retrieval, conflict, evaluation, report, budget)
streaming/    section emitter + progress logging
llm/          Groq client
tests/        pytest suite
outputs/      per-run reports, cache, logs, aria_state.db
design/       DESIGN.md
main.py       CLI entrypoint
api/          FastAPI server for the web UI
web/static/   Chat frontend (HTML, CSS, JS)
```

---

## Bonus features

- **Context budgeting** ù token/URL/chunk limits per task from complexity (`agents/context_budget.py`)
- **Citation verification** ù claim vs cached source text (`agents/citation_verify.py`)
- **Multi-hop DAG** ù task dependencies enforced in memory `get_ready_tasks()`
- **Streaming** ù `--- SECTION: {title} ---` on stdout + `report.partial.md` during synthesis
