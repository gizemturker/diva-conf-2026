# Agent or Workflow?

> Same LLM. Same data. Three architectures. Thirteen-point spread.

This repo contains the dataset, code, and ground-truth labels behind a Diva Conf 2026 talk on the agent-vs-workflow architecture decision in production AI systems.

- **Talk:** *Agent or Workflow — Matching the Right Tool to the Right Job*
- **Speaker:** Gizem Türker · [@gizemturkerdev](https://twitter.com/gizemturkerdev)
- **Conference:** Diva Conf 2026 · 16 May 2026 · Istanbul

---

## TL;DR

I tested three architectures from Anthropic's taxonomy on the same 100-ticket customer support dataset, with the same model (Claude Haiku 4.5). Only the architecture changed.

| Pattern | Accuracy | HARD tier | Cost (100t) | Avg Latency |
|---|---|---|---|---|
| **Prompt Chaining** (workflow) | **77%** | **100%** | $0.057 | 2.4s |
| **Routing** (workflow) | 66% | 80% | $0.082 | 1.8s |
| **Pure Agent** | 64% | 40% | $0.162 | 7.5s |

The math: `P(chain) = p₁ × p₂ × ... × pₙ`
Prediction for a 5-step agent at 85% per-step reliability: `0.85⁵ = 0.44`
Observed on HARD tier: `0.40`
Within four points of prediction.

**The pure agent was 2.85× more expensive and 13 points less accurate on the same problem.**

---

## Why this exists

Most production AI systems are sold as *agents* but built as *workflows*. Cursor, Claude Code, Perplexity, Replit Agent — public architectures average ~74% workflow.

This repo is a weekend test that mirrors the billion-dollar test. The numbers are reproducible, the dataset is open, and the code is small enough to read end-to-end.

---

## Repo structure

```
diva-conf-2026/
├── data/
│   ├── tickets.csv               # 100 ground-truth-labeled tickets
│   └── schema.md                 # intent/action taxonomy
├── src/
│   ├── prompt_chaining.py        # Pattern 1
│   ├── routing.py                # Pattern 2
│   ├── pure_agent.py             # Pattern 3
│   └── shared/
│       ├── client.py             # Anthropic client setup
│       ├── metrics.py            # accuracy/cost/latency collection
│       └── prompts.py            # all prompts in one place
├── results/
│   ├── chaining_results.json
│   ├── routing_results.json
│   └── agent_results.json
├── notebooks/
│   └── analysis.ipynb            # plots + math validation
├── requirements.txt
└── README.md
```

---

## Reproduce

```bash
# 1. Clone
git clone https://github.com/gizemturkerr/diva-conf-2026
cd diva-conf-2026

# 2. Install
pip install -r requirements.txt

# 3. Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...

# 4. Run all three patterns
python src/prompt_chaining.py
python src/routing.py
python src/pure_agent.py

# 5. View results
jupyter notebook notebooks/analysis.ipynb
```

- **Total API cost:** ~$0.30 for all three patterns
- **Runtime:** ~15 minutes
- **Model:** `claude-haiku-4-5` (held constant)

Swap in your own model in `src/shared/client.py` to see how the numbers move. The framework is model-agnostic.

---

## Test protocol

- **100 tickets** · 60 EASY / 25 MEDIUM / 15 HARD
- **3 languages** · English / Turkish / mixed (code-switching included)
- **11 intents** · 7 actions · hand-labeled ground truth
- **Single variable:** architecture (model, data, prompts-as-much-as-possible held constant)

HARD tier was specifically designed to break naive agent stacks: sarcasm, contradictory requests, missing context, multi-issue complexity, code-switching mid-sentence.

---

## The three architectures

### Pattern 1 — Prompt Chaining (workflow)
`Edge gate → Intent + Confidence → Routing table → Reply`

Four steps. Only one LLM call per ticket. The other three steps are deterministic Python: pattern-matching at the edge, table-driven routing, template-based reply. Classic workflow — the LLM lives in one specific slot, the rest is code.

### Pattern 2 — Routing (workflow)
`Router LLM → Domain Specialist`

A router LLM classifies the incoming ticket into a domain (order / returns / billing / tech / general), then hands it to a specialist LLM with a domain-tuned prompt. Two LLM calls per ticket. Vulnerable when the router misclassifies — the specialist is then solving the wrong problem.

### Pattern 3 — Pure Agent
`Intent → Entities → Policy → Reply → Action`

The LLM gets a toolkit and decides which tool to call, in what order. Roughly five LLM calls per ticket on average — the model loops until it decides it's done. Most flexible, most expensive, weakest on HARD tickets.

---

## The 5-Dimension framework

For every component in your production stack, ask:

1. **Determinism** — Do I want the same output for the same input?
2. **Cost** — What's my token budget per task?
3. **Observability** — Where do I look when things break?
4. **Debuggability** — Who catches cascading semantic failures?
5. **Human oversight** — Are there irreversible actions?

If most answers point to *agent*: agent may win. Otherwise: workflow.

---

## 30-day audit

If you run a version of this test against a component in your own production stack, DM me on X at [@gizemturkerdev](https://twitter.com/gizemturkerdev) with `Subject: 30-day audit`.

The top 5 stories will be written up publicly. Architecture wins — not the engineer.

---

## Sources & prior art

This work stands on three things. None of them are mine.

- Anthropic · [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) (Schluntz & Zhang, Dec 2024) — the taxonomy
- LangChain · [Lance Martin reference implementation](https://github.com/langchain-ai/langgraph) — the working code
- Andrew Ng · Sequoia AI Ascent 2024 — the HumanEval data point (GPT-3.5 + workflow > GPT-4 zero-shot)
- Barry Zhang · Anthropic AI Engineer Summit 2025 — the 1M tickets/month extrapolation

For deeper reading, see [`docs/reading-list.md`](docs/reading-list.md).

---

## License

- **Code:** MIT
- **Data & ground truth:** CC-BY-4.0

Use it, fork it, run it on your own model. If you publish results, a link back is appreciated but not required.

---

## Citation

If you use the dataset or methodology in your work:

```bibtex
@misc{turker2026agentworkflow,
  author       = {Türker, Gizem},
  title        = {Agent or Workflow: A 100-Ticket Reproducible Test},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/gizemturkerr/diva-conf-2026}}
}
```

---

**Workflow ships. Agents demo.**
