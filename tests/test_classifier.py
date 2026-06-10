"""Classifier heuristic tests."""
from __future__ import annotations

import pytest

from router.classifier import classify


def test_easy_request_routes_to_slm():
    out = classify("What is the capital of France?")
    assert out.route == "slm"
    assert out.complexity < 0.5


def test_hard_request_routes_to_llm():
    out = classify("Analyze the trade-offs between strong and eventual consistency for a multi-region event store")
    assert out.route == "llm"
    assert out.complexity >= 0.5


def test_translation_request_is_slm():
    out = classify("Translate 'good morning' to Japanese")
    assert out.route == "slm"


def test_long_request_skews_to_llm():
    long_request = (
        "Analyze and explain the architectural trade-offs we should consider when "
        "designing a multi-region distributed cache for our high-throughput payments "
        "platform, comparing strong vs eventual consistency and reasoning about the "
        "implications for write latency and read-your-writes guarantees in detail"
    )
    out = classify(long_request)
    # Multiple high signals (analyze, explain, trade-off, design, compare, reason) + length
    assert out.route == "llm"
    assert out.complexity >= 0.7


def test_empty_input_defaults_to_slm():
    out = classify("")
    assert out.route == "slm"
    assert out.complexity == 0.0


def test_threshold_is_configurable():
    text = "Compare two approaches briefly"
    high = classify(text, threshold=0.99)
    low = classify(text, threshold=0.01)
    assert high.route == "slm"
    assert low.route == "llm"
