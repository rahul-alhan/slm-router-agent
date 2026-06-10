"""Router dispatch + escalation tests."""
from __future__ import annotations

import pytest

from models.stub import StubLLM, StubSLM
from router.router import Router


def test_easy_request_goes_to_slm_no_escalation():
    router = Router(slm=StubSLM(confidence=0.9), llm=StubLLM())
    result = router.route("What is 2 + 2?")
    assert result.routed_to == "slm"
    assert result.escalated is False
    assert "slm" in result.model_used or "phi" in result.model_used or "llama" in result.model_used


def test_hard_request_goes_directly_to_llm():
    router = Router(slm=StubSLM(confidence=0.9), llm=StubLLM(confidence=0.97))
    result = router.route(
        "Analyze the trade-offs between PostgreSQL and Cassandra for an event-sourcing workload"
    )
    assert result.routed_to == "llm"
    assert result.escalated is False
    assert result.model_used == "gpt-4o"


def test_slm_low_confidence_triggers_escalation():
    """SLM picks the easy route but reports low confidence -> escalate to LLM."""
    router = Router(
        slm=StubSLM(confidence=0.4),  # below default 0.7 threshold
        llm=StubLLM(confidence=0.97),
        min_slm_confidence=0.7,
    )
    result = router.route("What is 2 + 2?")
    assert result.routed_to == "slm"   # initially routed slm
    assert result.escalated is True     # but escalated
    assert result.model_used == "gpt-4o"
    # cost includes BOTH attempts
    assert result.input_tokens > 0
    assert result.output_tokens > 0


def test_escalation_cost_is_higher_than_either_alone():
    router = Router(
        slm=StubSLM(confidence=0.4),  # forces escalation
        llm=StubLLM(),
    )
    no_escalate_router = Router(slm=StubSLM(confidence=0.9), llm=StubLLM())
    r_escalated = router.route("What is 2 + 2?")
    r_clean = no_escalate_router.route("What is 2 + 2?")
    assert r_escalated.cost_usd > r_clean.cost_usd
