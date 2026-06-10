# SLM Router Agent — Heterogeneous Routing Between Small and Large Language Models

[![ci](https://github.com/rahul-alhan/slm-router-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/rahul-alhan/slm-router-agent/actions/workflows/ci.yml)

Implementation of the **heterogeneous model routing** pattern formalized in NVIDIA Research's *"Small Language Models are the Future of Agentic AI"* (June 2026). A lightweight task-complexity classifier decides, per turn, whether to send a request to a fast/cheap **SLM** (Phi-3.5 Mini, Llama-3.2-1B, Gemma-2B) or to a heavyweight **LLM** (GPT-4o, Claude Opus 4.7). Tracks **cost-per-completed-task** end-to-end so you can prove the saving in dollars, not vibes.

> 70–80% of agent turns are routine intent classification or extraction — the kind of work an SLM handles for ~10× lower cost than calling the frontier model. This repo gives you the harness to find out for your workload.

---

## Why now

NVIDIA's June 2026 paper made three claims that shifted senior-AI hiring requirements within weeks:

1. **Most agentic turns don't need a frontier LLM** — SLMs handle the routine slice indistinguishably at 10× lower cost
2. **Heterogeneous serving is the dominant production architecture for 2026** — the per-turn routing decision is now table-stakes
3. **The classifier is the new bottleneck** — bad routing erases the cost savings instantly

This repo is the minimal honest implementation of that pattern: a complexity classifier, a router, two model wrappers, and a cost tracker that lets you measure the actual lift.

---

## Architecture

```
                ┌────────────────────┐
   request ──▶  │  task_classifier   │  ──▶  complexity score ∈ [0, 1]
                └────────────────────┘
                          │
                          ▼
                ┌────────────────────┐
                │       router       │  threshold (default 0.5)
                └─────┬──────────┬───┘
                      │          │
                 LOW  ▼          ▼  HIGH
              ┌───────────┐  ┌───────────┐
              │    SLM    │  │    LLM    │
              │  Phi-3.5  │  │   GPT-4o  │
              └─────┬─────┘  └─────┬─────┘
                    │              │
                    └──────┬───────┘
                           ▼
                  ┌─────────────────┐
                  │   cost tracker  │  $ per task, % SLM hit-rate,
                  └─────────────────┘  fallback rate, latency p95
```

The classifier is a small fine-tunable transformer (or, in this repo, a heuristic + few-shot fallback) that scores complexity from the request alone, **before any model is called**. If the SLM's confidence on its own answer falls below `min_slm_confidence`, the request is escalated to the LLM — so misrouted "easy" requests don't ship bad answers.

---

## Quickstart

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
# Optional: serve a real SLM via Ollama. Otherwise the SLM wrapper uses a stub.
# ollama pull phi3.5:3.8b

# 1. Route a single request
python -m router.cli classify --text "What's 2 + 2?"
python -m router.cli classify --text "Analyze the trade-offs between PostgreSQL and Cassandra for our event-sourcing workload"

# 2. Run a synthetic workload + emit cost report
python -m bench.workload --n 200 --out reports/bench.json
python -m metrics.cost --report reports/bench.json
```

A typical report looks like:

```
=== Routing Report ===
  total requests:        200
  slm route:             148  (74.0%)
  llm route:              52  (26.0%)
  slm escalations to llm:  9  (6.1% of slm route)

=== Cost ===
  baseline (all-LLM):   $0.4800
  routed (this run):    $0.1240
  saving:               74.2%
  cost per 1k tokens:   $0.062  (SLM) | $2.500 (LLM)
```

---

## Repository Layout

```
slm-router-agent/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── LICENSE
├── .gitignore
├── .github/workflows/ci.yml
├── router/
│   ├── __init__.py
│   ├── classifier.py        # complexity scorer (heuristic + LLM judge fallback)
│   ├── router.py            # dispatch SLM/LLM with escalation on low SLM confidence
│   └── cli.py               # one-shot classification CLI
├── models/
│   ├── __init__.py
│   ├── slm.py               # Phi-3.5 / Llama-3.2-1B / Ollama wrapper
│   ├── llm.py               # OpenAI / Anthropic wrapper
│   └── stub.py              # deterministic stub for tests
├── metrics/
│   ├── __init__.py
│   ├── cost.py              # cost-per-task + savings vs baseline
│   └── pricing.py           # per-model $ per 1M tokens
├── bench/
│   ├── __init__.py
│   └── workload.py          # synthetic request generator + scorer
└── tests/
    ├── test_classifier.py
    ├── test_router.py
    ├── test_cost.py
    └── test_workload.py
```

---

## Design Choices

| Decision | Rationale |
|---|---|
| **Classifier decides BEFORE any model call** | Routing after a model call is just A/B-after-the-fact; the cost savings are gone |
| **SLM confidence triggers escalation** | If the SLM is unsure (its own self-reported confidence below threshold), escalate to LLM — preserves quality |
| **Stub model for tests** | CI doesn't need GPT-4 quota; tests exercise routing logic + cost math |
| **Per-model pricing in a dict** | Easy to update as providers change rates; no API call needed for cost calc |
| **Cost reports include baseline-all-LLM comparison** | Without the baseline, the % saving is unmeasurable |
| **Fallback rate is a first-class metric** | High fallback = bad classifier; this is the canary metric |

---

## Pairs with

- [`multi-agent-supervisor`](https://github.com/rahul-alhan/multi-agent-supervisor) — the supervisor can pick SLM vs LLM per worker using this router, so worker cost-per-call drops by ~70% on routine tasks
- [`llm-observability-stack`](https://github.com/rahul-alhan/llm-observability-stack) — emit routing decisions + costs as trace metadata
- [`local-llm-serving-bench`](https://github.com/rahul-alhan/local-llm-serving-bench) — measures the throughput side of the SLM serving stack (vLLM / Ollama / llama.cpp) once you've decided to deploy locally

---

## Running Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover the classifier (heuristic boundaries), the router (escalation logic), the cost math (savings calc + baseline comparison), and a synthetic workload run — all without network calls.

---

## License

MIT
