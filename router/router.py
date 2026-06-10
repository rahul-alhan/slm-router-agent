"""Router — dispatches to SLM or LLM, escalates on low SLM confidence."""
from __future__ import annotations

from dataclasses import dataclass

from metrics.pricing import cost_usd

from .classifier import classify


@dataclass
class RouteResult:
    text: str
    model_used: str
    routed_to: str         # "slm" or "llm"
    escalated: bool        # True if started slm and escalated to llm
    complexity: float
    confidence: float
    cost_usd: float
    input_tokens: int
    output_tokens: int


class Router:
    def __init__(
        self,
        slm,
        llm,
        complexity_threshold: float = 0.5,
        min_slm_confidence: float = 0.7,
    ):
        self.slm = slm
        self.llm = llm
        self.complexity_threshold = complexity_threshold
        self.min_slm_confidence = min_slm_confidence

    def route(self, prompt: str) -> RouteResult:
        decision = classify(prompt, threshold=self.complexity_threshold)
        escalated = False

        if decision.route == "slm":
            slm_resp = self.slm.generate(prompt)
            if slm_resp.confidence < self.min_slm_confidence:
                # Escalate
                escalated = True
                llm_resp = self.llm.generate(prompt)
                # Cost = both SLM attempt + LLM call
                total_cost = cost_usd(slm_resp.model, slm_resp.input_tokens, slm_resp.output_tokens) \
                           + cost_usd(llm_resp.model, llm_resp.input_tokens, llm_resp.output_tokens)
                return RouteResult(
                    text=llm_resp.text,
                    model_used=llm_resp.model,
                    routed_to="slm",
                    escalated=True,
                    complexity=decision.complexity,
                    confidence=llm_resp.confidence,
                    cost_usd=total_cost,
                    input_tokens=slm_resp.input_tokens + llm_resp.input_tokens,
                    output_tokens=slm_resp.output_tokens + llm_resp.output_tokens,
                )
            return RouteResult(
                text=slm_resp.text,
                model_used=slm_resp.model,
                routed_to="slm",
                escalated=False,
                complexity=decision.complexity,
                confidence=slm_resp.confidence,
                cost_usd=cost_usd(slm_resp.model, slm_resp.input_tokens, slm_resp.output_tokens),
                input_tokens=slm_resp.input_tokens,
                output_tokens=slm_resp.output_tokens,
            )

        # high-complexity route -> LLM
        llm_resp = self.llm.generate(prompt)
        return RouteResult(
            text=llm_resp.text,
            model_used=llm_resp.model,
            routed_to="llm",
            escalated=False,
            complexity=decision.complexity,
            confidence=llm_resp.confidence,
            cost_usd=cost_usd(llm_resp.model, llm_resp.input_tokens, llm_resp.output_tokens),
            input_tokens=llm_resp.input_tokens,
            output_tokens=llm_resp.output_tokens,
        )
