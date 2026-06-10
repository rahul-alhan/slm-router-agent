"""Deterministic model stubs for tests + CI."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelResponse:
    text: str
    confidence: float
    input_tokens: int
    output_tokens: int
    model: str


class StubSLM:
    """Returns a canned response; reports a fixed confidence."""
    name: str = "phi-3.5-mini"

    def __init__(self, confidence: float = 0.85, output: str = "stub-slm-response"):
        self._confidence = confidence
        self._output = output

    def generate(self, prompt: str) -> ModelResponse:
        return ModelResponse(
            text=self._output,
            confidence=self._confidence,
            input_tokens=max(10, len(prompt.split())),
            output_tokens=max(5, len(self._output.split())),
            model=self.name,
        )


class StubLLM:
    name: str = "gpt-4o"

    def __init__(self, confidence: float = 0.95, output: str = "stub-llm-response"):
        self._confidence = confidence
        self._output = output

    def generate(self, prompt: str) -> ModelResponse:
        return ModelResponse(
            text=self._output,
            confidence=self._confidence,
            input_tokens=max(10, len(prompt.split())),
            output_tokens=max(5, len(self._output.split())),
            model=self.name,
        )
