"""Cost aggregation + savings vs all-LLM baseline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .pricing import cost_usd


def aggregate_cost(results: Iterable[dict]) -> dict:
    """Given an iterable of route-result dicts, compute headline metrics."""
    results = list(results)
    n = len(results)
    if n == 0:
        return {"n": 0}

    slm_count = sum(1 for r in results if r["routed_to"] == "slm" and not r["escalated"])
    llm_count = sum(1 for r in results if r["routed_to"] == "llm")
    escalations = sum(1 for r in results if r["escalated"])
    total_cost = sum(r["cost_usd"] for r in results)

    # Baseline: all-LLM equivalent — assume the LLM rate for all token counts
    baseline_model = "gpt-4o"
    baseline_cost = sum(cost_usd(baseline_model, r["input_tokens"], r["output_tokens"]) for r in results)

    saving = baseline_cost - total_cost
    saving_pct = saving / baseline_cost if baseline_cost > 0 else 0.0

    return {
        "n": n,
        "slm_route": slm_count,
        "llm_route": llm_count,
        "escalations": escalations,
        "slm_route_pct": slm_count / n,
        "llm_route_pct": llm_count / n,
        "escalation_pct_of_slm_route": (escalations / (slm_count + escalations)) if (slm_count + escalations) else 0.0,
        "total_cost_usd": round(total_cost, 4),
        "baseline_all_llm_usd": round(baseline_cost, 4),
        "saving_usd": round(saving, 4),
        "saving_pct": round(saving_pct, 4),
    }


def load_report(path: str) -> list[dict]:
    raw = json.loads(Path(path).read_text())
    return raw if isinstance(raw, list) else raw.get("results", [])
