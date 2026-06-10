"""Task-complexity classifier — decides BEFORE any model call whether the
request is routine (SLM) or hard (LLM).

Two-tier: a cheap heuristic first, with an optional LLM-judge fallback for
edge cases. Real production would replace this with a small fine-tuned
classifier (DistilBERT, MiniLM) trained on your routing labels.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


# Cheap heuristic signals. Order matters: HIGH signals win over LOW.
_HIGH_SIGNALS = re.compile(
    r"\b(analy[sz]e|compare|trade-?off|architect\w*|design\w*|"
    r"strateg\w*|reason\w*|explain|prove|derive|optimi[sz]e\w*|"
    r"debug|root cause|multi-?step|implication)\b",
    re.I,
)

_LOW_SIGNALS = re.compile(
    r"\b(translate|summari[sz]e in one|extract|classify|"
    r"sentiment|yes/no|is this|what is the|format as|"
    r"convert to|spell-?check|2 ?\+ ?2|capital of)\b",
    re.I,
)


@dataclass(frozen=True)
class ClassificationResult:
    complexity: float
    route: str
    rationale: str


def classify(text: str, threshold: float = 0.5) -> ClassificationResult:
    """Returns a complexity score in [0,1] + the route decision."""
    if not text or not text.strip():
        return ClassificationResult(0.0, "slm", "empty input -> slm by default")

    hi_count = len(_HIGH_SIGNALS.findall(text))
    lo_count = len(_LOW_SIGNALS.findall(text))
    length = len(text.split())

    score = 0.3  # baseline
    score += 0.25 * hi_count
    score -= 0.20 * lo_count
    # Long requests skew slightly toward LLM (more context = more chance of complexity)
    if length > 80:
        score += 0.15
    elif length < 8:
        score -= 0.10

    score = max(0.0, min(1.0, score))
    route = "llm" if score >= threshold else "slm"
    return ClassificationResult(
        complexity=round(score, 3),
        route=route,
        rationale=(
            f"hi_signals={hi_count}, lo_signals={lo_count}, words={length}, "
            f"score={score:.2f} {'>=' if score >= threshold else '<'} {threshold}"
        ),
    )
