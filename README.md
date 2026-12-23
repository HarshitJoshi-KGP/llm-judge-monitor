# LLM Judge Evaluation & Monitoring Framework

[![tests](https://github.com/HarshitJoshi-KGP/llm-judge-monitor/actions/workflows/tests.yml/badge.svg)](https://github.com/HarshitJoshi-KGP/llm-judge-monitor/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://bsolwbeumuzewuyl4g6x9r.streamlit.app/)

![Dashboard](docs/dashboard.png)

A lightweight system for scoring LLM outputs, measuring agreement with human labels, and detecting when the automated judge itself drifts.

Designed as a practical systems layer around LLM-as-judge research (single judge vs hierarchy, calibration, confidence from disagreement).

## What is implemented

- Single-judge and hierarchy-of-judges scoring (mean aggregation)
- Disagreement-based confidence score
- Versioned prompt templates (create / list via API)
- Calibration metrics against human labels: Spearman, Pearson, MAE, MSE
- Drift detection between batches: PSI and KL divergence for size, plus a significance test (paired when both batches score the same answers, permutation otherwise)
- Request logging to SQLite (scores, latency, human labels, batch id)
- Simple in-process cache (still writes an Evaluation row on hits so batches stay complete)
- FastAPI service with OpenAPI docs
- Streamlit dashboard for live evaluation, calibration, and drift
- Deterministic quality-aware mock judges (good vs bad answers produce separable scores)
- Optional OpenAI-compatible judge: retries on 429/5xx/timeouts, token-based cost accounting, never fabricates a score (missing key, exhausted retries or an unparseable reply raise an error; the API returns 502)
- Optional real multi-model hierarchy via `HIERARCHY_MODELS`
- Seed script with three batches (reference, same-config, strict-judge) for calibration and drift demos
- `scripts/benchmark.py`: single vs hierarchy against your human labels, with a paired bootstrap CI on the Spearman difference
- Locust load-test file
- Unit/integration tests (metrics, judges, OpenAI judge against a mock transport, seed→drift end to end, API error handling)

## What is *not* implemented (intentionally kept out of the README claims)

- Full MLflow / W&B experiment tracking
- Cohen’s κ
- Automatic temperature or prompt A/B sweeps
- Failure-mode explorer UI
- Authentication / rate limiting
- Cost is 0 unless you set `JUDGE_INPUT_COST_PER_1M` / `JUDGE_OUTPUT_COST_PER_1M` for your provider

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run dashboard/app.py
```

The dashboard runs the API inside its own process on a temporary database with demo data. To host it on
Streamlit Community Cloud, set the main file to `dashboard/app.py`. No secrets needed.

To run the API separately, with a database that is kept:

```bash
python scripts/init_db.py
python scripts/seed_demo.py
uvicorn app.main:app --port 8000                                      # docs at http://localhost:8000/docs
API_URL=http://localhost:8000/api/v1 streamlit run dashboard/app.py   # second terminal
```

### Optional real LLM judge

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.groq.com/openai/v1   # or any compatible endpoint
export DEFAULT_JUDGE_MODEL=openai/gpt-oss-20b
```

When the key is present, `use_hierarchy=false` uses the real model. For `use_hierarchy=true`:

- set `HIERARCHY_MODELS=model-a,model-b,model-c` for a real multi-model hierarchy (same provider), or
- leave it unset to get the *demo mix* of one real model plus two mock judges, which is not a research setup.

A judge failure returns HTTP 502 rather than a made-up score. Set `JUDGE_INPUT_COST_PER_1M`
and `JUDGE_OUTPUT_COST_PER_1M` (USD) to log per-request cost. CORS allows only
`CORS_ORIGINS` (default: the local Streamlit dashboard).

### Benchmark: does the hierarchy actually help?

```bash
# your labels: CSV/JSONL with columns input, output, human_score
python scripts/benchmark.py --data data/my_labels.csv \
    --models gpt-4o-mini,gpt-4.1-mini,o4-mini --scale-max 10

python scripts/benchmark.py --demo      # offline smoke test with mock judges (not a result)
```

Prints Spearman / Pearson / MAE per judge and for the hierarchy, drops and counts rows where a
judge failed, and reports a 95% bootstrap CI on Spearman(hierarchy) − Spearman(single). Use 100+
labeled samples (e.g. a subset of MT-Bench human judgments or SummEval) or the CI will be too wide to
conclude anything.

## Project layout

```
app/
  api/          # FastAPI routes
  core/         # Settings
  db/           # SQLAlchemy models + session
  judges/       # Mock, OpenAI-compatible, Hierarchy
  metrics/      # Calibration + drift
  models/       # Pydantic schemas
  services/     # Evaluation + monitoring logic
dashboard/      # Streamlit UI
scripts/        # init_db, seed_demo, locustfile
tests/
```

## Core experiments the code supports

| Experiment              | How to run                                      |
|-------------------------|-------------------------------------------------|
| Single vs hierarchy     | `use_hierarchy=true/false` on `/evaluate`       |
| Calibration             | Seed data → Dashboard → Calibration page        |
| Drift between batches   | Seed data → Dashboard → Drift Detection         |
| Prompt versioning       | `POST /api/v1/prompts` then pass `prompt_version` |

## Metrics (honest names)

- **Spearman / Pearson** – rank and linear correlation with human scores
- **MAE / MSE** – absolute and squared error on the 0–10 scale
- **PSI + KL** – distribution shift between two batches. PSI alone is misleading on small batches: with 30 scores
  each, two batches from the same judge crossed the usual 0.2 threshold 98% of the time. An alarm therefore also needs
  p < 0.05, which brings false alarms to about 5%. With 30 scores per batch it finds a 1-point shift only about 30% of
  the time, so score the same answers again (paired) or use 200 or more.
- **Confidence** – `1 - normalized_std` across hierarchy members


## Notes on the mock judges

The quality-aware mock uses keyword signals for the seed questions so that
good and bad answers receive separable scores and the calibration demo is
not degenerate. On arbitrary new questions it falls back to a weaker
lexical heuristic; it is **not** a substitute for a real LLM judge.
When `OPENAI_API_KEY` is set the service uses the real model instead.

## License

MIT
