"""CLI for one-shot classification + routing."""
from __future__ import annotations

import argparse
import json

from models.stub import StubLLM, StubSLM
from router.classifier import classify
from router.router import Router


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_class = sub.add_parser("classify")
    p_class.add_argument("--text", required=True)
    p_class.add_argument("--threshold", type=float, default=0.5)

    p_route = sub.add_parser("route")
    p_route.add_argument("--text", required=True)

    args = p.parse_args()

    if args.cmd == "classify":
        out = classify(args.text, threshold=args.threshold)
        print(json.dumps({
            "complexity": out.complexity, "route": out.route, "rationale": out.rationale,
        }, indent=2))
    else:
        router = Router(slm=StubSLM(), llm=StubLLM())
        result = router.route(args.text)
        print(json.dumps({
            "text": result.text, "model_used": result.model_used,
            "routed_to": result.routed_to, "escalated": result.escalated,
            "complexity": result.complexity, "cost_usd": result.cost_usd,
        }, indent=2))


if __name__ == "__main__":
    main()
