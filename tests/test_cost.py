"""Cost aggregation + savings calculation tests."""
from __future__ import annotations

from metrics.cost import aggregate_cost
from metrics.pricing import cost_usd


def test_pricing_known_model():
    # 1M input tokens at $0.15/M for gpt-4o-mini = $0.15
    assert abs(cost_usd("gpt-4o-mini", 1_000_000, 0) - 0.15) < 1e-9


def test_pricing_unknown_model_returns_zero():
    assert cost_usd("nonexistent-model", 1000, 1000) == 0.0


def test_aggregate_empty():
    assert aggregate_cost([]) == {"n": 0}


def test_aggregate_all_slm_route():
    # phi-3.5-mini @ 100 input + 50 output ≈ $0.000025 ; gpt-4o baseline ≈ $0.00075
    results = [
        {
            "routed_to": "slm", "escalated": False, "cost_usd": 0.000025,
            "input_tokens": 100, "output_tokens": 50,
        }
        for _ in range(10)
    ]
    summary = aggregate_cost(results)
    assert summary["n"] == 10
    assert summary["slm_route"] == 10
    assert summary["llm_route"] == 0
    assert summary["escalations"] == 0
    assert summary["saving_usd"] > 0  # SLM cheaper than baseline
    assert summary["saving_pct"] > 0.5  # massive saving on cheap requests


def test_aggregate_mixed_routes_show_savings():
    # 2 cheap SLM routes + 1 LLM route at the same token count as baseline ->
    # SLM ones save vs baseline; LLM one matches baseline. Net: savings positive.
    results = [
        {"routed_to": "slm", "escalated": False, "cost_usd": 0.000025, "input_tokens": 100, "output_tokens": 50},
        {"routed_to": "slm", "escalated": False, "cost_usd": 0.000025, "input_tokens": 100, "output_tokens": 50},
        {"routed_to": "llm", "escalated": False, "cost_usd": 0.0075, "input_tokens": 1000, "output_tokens": 500},
    ]
    summary = aggregate_cost(results)
    assert summary["slm_route"] == 2
    assert summary["llm_route"] == 1
    assert summary["slm_route_pct"] == 2 / 3
    assert summary["saving_pct"] > 0


def test_aggregate_counts_escalations():
    results = [
        {"routed_to": "slm", "escalated": True, "cost_usd": 0.51, "input_tokens": 1100, "output_tokens": 550},
        {"routed_to": "slm", "escalated": False, "cost_usd": 0.01, "input_tokens": 100, "output_tokens": 50},
    ]
    summary = aggregate_cost(results)
    assert summary["escalations"] == 1
    # escalation_pct of slm route = 1/2 = 0.5
    assert abs(summary["escalation_pct_of_slm_route"] - 0.5) < 1e-9
