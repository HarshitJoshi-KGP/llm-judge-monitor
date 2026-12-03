import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


def test_load_rows_rescales_to_0_10(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("input,output,human_score\nq1,a1,5\nq2,a2,2.5\n")
    rows = bench.load_rows(p, scale_max=5)
    assert [r[2] for r in rows] == [10.0, 5.0]


def test_load_rows_jsonl(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"input":"q","output":"a","human_score":8}\n')
    assert bench.load_rows(p, 10)[0] == ("q", "a", 8.0)


def test_bootstrap_ci_brackets_a_real_gap():
    human = list(range(40))
    good = [h + (1 if h % 2 else -1) * 0.2 for h in human]       # tracks human closely
    bad = [(h * 7) % 40 for h in human]                           # scrambled
    lo, hi = bench.bootstrap_diff_ci(bad, good, human, n_boot=300)
    assert lo > 0 and hi > lo
