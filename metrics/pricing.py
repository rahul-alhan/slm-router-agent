"""Per-model pricing (USD per 1M tokens). Keep updated as providers change rates."""
from __future__ import annotations

# Approximate pricing as of June 2026. Real values fluctuate; this is the
# single source of truth in this repo, intentionally a plain dict.
PRICING_PER_M = {
    # Frontier
    "gpt-4o":               {"input": 2.50, "output": 10.00},
    "gpt-4o-mini":          {"input": 0.15, "output": 0.60},
    "claude-3-5-sonnet":    {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku":     {"input": 0.80, "output": 4.00},
    # SLMs (cloud)
    "phi-3.5-mini":         {"input": 0.10, "output": 0.30},
    "llama-3.2-1b":         {"input": 0.05, "output": 0.20},
    "gemma-2b":             {"input": 0.05, "output": 0.20},
    # Local serving (effective $ if you do the math on GPU rental + utilisation)
    "phi-3.5-mini-local":   {"input": 0.02, "output": 0.06},
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in PRICING_PER_M:
        return 0.0
    p = PRICING_PER_M[model]
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000
