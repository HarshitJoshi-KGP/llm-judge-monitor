#!/usr/bin/env python3
"""Benchmark single judge vs hierarchy against human labels.

Real run (OpenAI-compatible endpoint; each model is one judge, hierarchy = mean of all):
    export OPENAI_API_KEY=... OPENAI_BASE_URL=...
    python scripts/benchmark.py --data data/my_labels.csv --models gpt-4o-mini,gpt-4.1-mini,o4-mini

Data file: CSV (or JSONL) with columns  input, output, human_score
(use --scale-max if human scores are not 0-10, e.g. --scale-max 5 for 1-5 ratings).

Offline smoke test (mock judges, built-in seed samples - NOT a real result):
    python scripts/benchmark.py --demo

Reports Spearman / Pearson / MAE for the single judge (first model) and the
hierarchy, plus a paired bootstrap 95% CI on the Spearman difference
(hierarchy - single). Rows where any judge fails are dropped and counted.
"""

import argparse
import asyncio
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.judges import JudgeError, MockJudge, OpenAIJudge  # noqa: E402
from app.judges.mock import LenientMockJudge, StrictMockJudge  # noqa: E402
from app.metrics.calibration import mean_abs_error, pearson_corr as pearson, spearman_corr as spearman  # noqa: E402

DEFAULT_TEMPLATE = "INPUT:\n{input}\n\nOUTPUT:\n{output}\n\nScore the OUTPUT from 0 to 10."


def load_rows(path: Path, scale_max: float):
    rows = []
    if path.suffix == ".jsonl":
        raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        with path.open(newline="", encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
    for r in raw:
        rows.append((r["input"], r["output"], float(r["human_score"]) * 10.0 / scale_max))
    return rows


async def run_judges(rows, judges, concurrency: int):
    """Return scores[judge_idx][row_idx] (None on failure)."""
    sem = asyncio.Semaphore(concurrency)
    scores = [[None] * len(rows) for _ in judges]
    costs = [0.0] * len(judges)
    failures = [0] * len(judges)

    async def one(ji, ri):
        inp, out, _ = rows[ri]
        async with sem:
            try:
                res = await judges[ji].score(inp, out, DEFAULT_TEMPLATE)
            except JudgeError as e:
                failures[ji] += 1
                print(f"  [judge {judges[ji].name} row {ri}] {e}", file=sys.stderr)
                return
        scores[ji][ri] = res.score
        costs[ji] += res.cost_usd

    await asyncio.gather(*(one(ji, ri) for ji in range(len(judges)) for ri in range(len(rows))))
    return scores, costs, failures


def bootstrap_diff_ci(single, hier, human, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    s, h, y = map(np.asarray, (single, hier, human))
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        a, b = spearman(list(h[idx]), list(y[idx])), spearman(list(s[idx]), list(y[idx]))
        if a is not None and b is not None and not (np.isnan(a) or np.isnan(b)):
            diffs.append(a - b)
    if not diffs:
        return None
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def summarize(name, preds, human):
    return {
        "name": name,
        "spearman": spearman(preds, human),
        "pearson": pearson(preds, human),
        "mae": mean_abs_error(preds, human),
    }


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--models", help="comma-separated model names (>=2 for a hierarchy)")
    ap.add_argument("--demo", action="store_true", help="mock judges + built-in seed samples")
    ap.add_argument("--scale-max", type=float, default=10.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    if args.demo:
        import importlib.util

        spec = importlib.util.spec_from_file_location("seed_demo", Path(__file__).with_name("seed_demo.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rows = [(i, o, h) for i, o, h in mod.SAMPLES]
        judges = [MockJudge(name="mock-balanced"), StrictMockJudge(), LenientMockJudge()]
        print("DEMO MODE: mock judges are keyword-tuned to the seed topics; these numbers are not a result.\n")
    else:
        if not args.data or not args.models:
            ap.error("--data and --models are required unless --demo is set")
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        if len(models) < 2:
            ap.error("--models needs at least 2 models to compare single vs hierarchy")
        rows = load_rows(args.data, args.scale_max)
        judges = [OpenAIJudge(name=m, model=m) for m in models]

    print(f"{len(rows)} labeled samples, {len(judges)} judges: {[j.name for j in judges]}")
    scores, costs, failures = await run_judges(rows, judges, args.concurrency)

    ok = [i for i in range(len(rows)) if all(scores[j][i] is not None for j in range(len(judges)))]
    dropped = len(rows) - len(ok)
    if len(ok) < 5:
        sys.exit(f"Only {len(ok)} rows scored by every judge; need >= 5. Failures per judge: {failures}")

    human = [rows[i][2] for i in ok]
    per_judge = [[scores[j][i] for i in ok] for j in range(len(judges))]
    hier_scores = [float(np.mean([pj[k] for pj in per_judge])) for k in range(len(ok))]
    single_scores = per_judge[0]

    table = [summarize(f"single ({judges[0].name})", single_scores, human)]
    table += [summarize(f"judge {judges[j].name}", per_judge[j], human) for j in range(1, len(judges))]
    table.append(summarize(f"hierarchy (mean of {len(judges)})", hier_scores, human))
    ci = bootstrap_diff_ci(single_scores, hier_scores, human)

    print(f"\nScored by all judges: {len(ok)}/{len(rows)}  (dropped {dropped}; failures per judge {failures})")
    print(f"{'':36s}{'Spearman':>10s}{'Pearson':>10s}{'MAE':>8s}")
    for r in table:
        print(f"{r['name']:36s}{r['spearman']:10.3f}{r['pearson']:10.3f}{r['mae']:8.2f}")
    if ci:
        print(f"\nSpearman(hierarchy) - Spearman(single): 95% bootstrap CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        print("  CI excluding 0 => the hierarchy lift is unlikely to be sampling noise." if ci[0] > 0 or ci[1] < 0
              else "  CI includes 0 => no reliable difference at this sample size.")
    print(f"Total judge cost: ${sum(costs):.4f}")

    args.out.mkdir(exist_ok=True)
    path = args.out / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps({"n": len(ok), "dropped": dropped, "failures": failures,
                                "table": table, "spearman_diff_ci95": ci, "cost_usd": sum(costs),
                                "demo": args.demo}, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    asyncio.run(main())
