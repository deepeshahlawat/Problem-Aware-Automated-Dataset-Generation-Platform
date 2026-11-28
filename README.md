# dsagent: Problem-Aware Automated Dataset Generation

Code for the B.Tech minor project. The full design specification is [`docs/DESIGN_SPEC.md`](docs/DESIGN_SPEC.md); the literature review behind the locked decisions is [`docs/RESEARCH_DESIGN_LESSONS.md`](docs/RESEARCH_DESIGN_LESSONS.md).

## Setup (Windows, Git Bash or PowerShell)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
cp .env.example .env        # then fill in ANTHROPIC_API_KEY (or use `ant auth login`)
.venv/Scripts/python -m pytest
```

Extra dependency groups (installed when the matching stage is built): `.[data]` (Polars, DuckDB, Pandera, datasketch) and `.[ml]` (scikit-learn, LightGBM, SHAP).

## Status (build order, README section 22)

| Part | Status |
|---|---|
| Repo skeleton, config (`src/dsagent/config.py`) | done |
| Pydantic contracts (`src/dsagent/schemas/`) | done, tested |
| LLM wrapper + call cache + budget (`src/dsagent/llm/`) | done, tested with a fake backend |
| Evaluation (`eval/run_scorecard.py`, `eval/run_examples.py`) | **Hazard suite of 5** (Delhi, bank, bike, hotel, student: each with an independently documented leak/duplicate hazard) **+ 2 controls** (laptops, wine). Standard scorecard, naive vs ours, 5 repeats: ours better in 5/5 hazard cases (+3 to +292 pts deployable skill), ties on both controls; see `docs/SCORECARD.md` |
| Stage 1 requirement analyser (`src/dsagent/stages/requirement.py`) | done, tested; E1 run with 2 models (F1 0.739 / 0.724, see `docs/MODEL_CHOICE.md`) |
| Stage 2 source discovery (`src/dsagent/stages/discovery/`) | done, tested; live dry runs on Delhi houses and laptops (`eval/run_discovery.py`) |
| Stage 4 integration (`src/dsagent/stages/integration/`) | done; run on real data (5 real-data bugs fixed) |
| Stage 5 validation (`src/dsagent/stages/validation.py`) | done; run on real data |
| Stage 6 recency + Stage 7 relevance engine (`src/dsagent/stages/recency.py`, `relevance/`) | done; run end-to-end on real laptop + Delhi data (111 tests total) |
| Stages 3 (acquisition agents) + LangGraph orchestration (weeks 8-9) | next |

## Rules that the code enforces
- All LLM calls go through `dsagent.llm.LLMClient.structured()`. It uses a Pydantic output schema, retries then rejects invalid output, and uses the SQLite call cache and the run budget.
- Thresholds, weights and half-lives live in `config.py`.
- Every stage gets unit tests on small fixture data before it is wired into the graph.

## Demo (MVP web app)

**Windows PowerShell** (run each line separately; PowerShell 5.1 has no `&&`):
```powershell
cd dataset-agent
.\.venv\Scripts\python.exe -m uvicorn dsagent.api.main:app --port 8000
```

**Git Bash:**
```bash
cd dataset-agent && .venv/Scripts/python -m uvicorn dsagent.api.main:app --port 8000
```

First time only, install the dependencies: `.\.venv\Scripts\python.exe -m pip install -e ".[data,ml,api,dev]"`.
If port 8000 is busy, add `--port 8001` and open that port instead.
Open http://localhost:8000. Flow: problem → review the spec (untick features) → review the feasibility report → build → results:
- rows delivered, columns kept, holdout score and LLM cost;
- leakage blocked;
- feature relevance with reasons;
- quality report;
- downloads and a dataset preview.

If validation needs review (e.g. an unknown currency), nothing is delivered until you press "Continue anyway (provisional)".

### Where the data comes from
1. **Registered files first:** the open files listed in `data/sources.json` (the seven examples). They are reviewed, trusted and fast.
2. **Live search second:** if no registered file fits the problem, the Hugging Face Hub is searched live. The best match is checked (the model must confirm that the matched column is *exactly* the target, not a proxy), then downloaded as Parquet into `data/raw/hf/` and built like any other source.
3. **Otherwise it stops honestly:** if no open dataset has the target (for example a city or company with no public data), the feasibility page says so and nothing is fabricated.

### Sharing the project (a fresh clone or zip is not enough on its own)
Three things are deliberately **not** in git (`.gitignore`), so a teammate must add them:
| What | Why it is not in git | Without it |
|---|---|---|
| `data/raw/*` (the example data files) | Licences: some files may not be redistributed (see `data/README.md`) | every example says "File missing / no trustable source". Download them as in `data/README.md`, or copy the folder |
| `.cache/llm_cache.sqlite` (saved model answers) | Machine-local cache | examples call the model again (a fraction of a cent each) and answers may differ slightly |
| `.env` (your API key) | Secret | the model cannot be called at all. Copy `.env.example` to `.env` and add **your own** OpenRouter key |
