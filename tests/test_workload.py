"""End-to-end workload runs with stub models."""
from __future__ import annotations

import json
from pathlib import Path

from bench.workload import generate, run_workload
from metrics.cost import aggregate_cost


def test_generate_returns_n_prompts():
    prompts = generate(50)
    assert len(prompts) == 50
    assert all(isinstance(p, str) and p for p in prompts)


def test_generate_is_deterministic_with_seed():
    a = generate(20, seed=42)
    b = generate(20, seed=42)
    assert a == b


def test_workload_writes_report_and_savings_are_positive(tmp_path):
    out = tmp_path / "report.json"
    results = run_workload(n=50, out_path=str(out))
    assert out.exists()
    on_disk = json.loads(out.read_text())
    assert len(on_disk) == 50

    summary = aggregate_cost(results)
    # With ~75% easy prompts -> ~75% SLM route -> significant savings
    assert summary["slm_route"] > summary["llm_route"]
    assert summary["saving_pct"] > 0.3
