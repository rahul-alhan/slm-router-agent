"""Synthetic workload — mix of easy and hard prompts to exercise the router."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from models.stub import StubLLM, StubSLM
from router.router import Router

EASY_PROMPTS = [
    "What's 2 + 2?",
    "Translate 'hello' to Spanish",
    "Classify the sentiment of: 'I love this product'",
    "Extract the email from: 'Contact me at rahul@example.com'",
    "Is this a question? 'Where is the train station'",
    "Summarize in one sentence: The quick brown fox jumps over the lazy dog.",
    "Capital of France",
    "Convert to JSON: name Rahul, age 30",
]

HARD_PROMPTS = [
    "Analyze the trade-offs between PostgreSQL and Cassandra for an event-sourcing workload at 10k events/sec",
    "Compare and explain why eventual consistency is preferred over strong consistency for product catalog reads",
    "Architect a multi-tenant feature flag system that supports per-customer rollout percentages and audit logs",
    "Debug this multi-step reasoning chain and identify the root cause of the wrong final answer",
    "Design an A/B test framework that handles sequential testing without alpha inflation",
]


def generate(n: int, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if rng.random() < 0.75:
            out.append(rng.choice(EASY_PROMPTS))
        else:
            out.append(rng.choice(HARD_PROMPTS))
    return out


def run_workload(n: int, out_path: str) -> list[dict]:
    # Use stub models so the benchmark is deterministic + offline
    slm = StubSLM(confidence=0.9)
    llm = StubLLM(confidence=0.97)
    router = Router(slm=slm, llm=llm)

    results = []
    for prompt in generate(n):
        r = router.route(prompt)
        results.append(asdict(r))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(results, indent=2))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--out", default="reports/bench.json")
    args = p.parse_args()
    results = run_workload(args.n, args.out)
    print(f"Wrote {len(results)} results -> {args.out}")


if __name__ == "__main__":
    main()
