"""
evaluator.py
============
3-pattern comparison evaluator for Diva Conf 2026 talk.

Compares Anthropic "Building Effective Agents" patterns:
  Pattern 1 — Prompt Chaining   (workflow_results.csv)
  Pattern 2 — Routing            (routing_results.csv)
  Pattern 3 — Pure Agent         (agent_results.csv)

For each pattern, computes:
  - Overall accuracy
  - Accuracy per tier (easy / medium / hard)
  - Accuracy per language
  - Total LLM calls
  - Total tokens
  - Avg tokens per ticket
  - Avg latency per ticket
  - Cost estimate (Haiku 4.5 pricing)

Outputs:
  - combined_summary.json  (for HTML dashboard)
  - Console comparison table
"""

import csv
import json
from pathlib import Path

# Haiku 4.5 pricing (USD per million tokens)
INPUT_PRICE_PER_M = 1.0
OUTPUT_PRICE_PER_M = 5.0
# Approximate ratio: assume ~70% input, 30% output for these prompts
INPUT_RATIO = 0.7
OUTPUT_RATIO = 0.3
BLENDED_PRICE_PER_M = INPUT_PRICE_PER_M * INPUT_RATIO + OUTPUT_PRICE_PER_M * OUTPUT_RATIO


def estimate_cost(total_tokens: int) -> float:
    """Estimated USD cost for a run."""
    return (total_tokens / 1_000_000) * BLENDED_PRICE_PER_M


def load_results(filepath: str) -> list:
    """Load a results CSV and parse numeric columns."""
    if not Path(filepath).exists():
        print(f"  WARNING: {filepath} not found — skipping")
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for r in rows:
        r["tokens"] = int(r.get("tokens", 0) or 0)
        r["llm_calls"] = int(r.get("llm_calls", 0) or 0)
        r["latency_sec"] = float(r.get("latency_sec", 0) or 0)
        # correct field may be "True"/"False" string
        c = r.get("correct", "False")
        r["correct"] = (c == "True") if isinstance(c, str) else bool(c)

    return rows


def analyze_pattern(name: str, results: list) -> dict:
    """Compute metrics for a single pattern's results."""
    if not results:
        return None

    total = len(results)
    correct = sum(1 for r in results if r["correct"])

    by_tier = {"easy": [], "medium": [], "hard": []}
    for r in results:
        tier = r.get("tier", "").lower()
        if tier in by_tier:
            by_tier[tier].append(r)

    by_lang = {}
    for r in results:
        lang = r.get("language", "unknown")
        by_lang.setdefault(lang, []).append(r)

    total_calls = sum(r["llm_calls"] for r in results)
    total_tokens = sum(r["tokens"] for r in results)
    total_latency = sum(r["latency_sec"] for r in results)
    cost = estimate_cost(total_tokens)

    return {
        "name": name,
        "total_tickets": total,
        "correct": correct,
        "overall_accuracy": round(correct / total * 100, 1) if total else 0,
        "by_tier": {
            tier: {
                "total": len(rows),
                "correct": sum(1 for r in rows if r["correct"]),
                "accuracy": round(sum(1 for r in rows if r["correct"]) / len(rows) * 100, 1) if rows else 0,
            }
            for tier, rows in by_tier.items()
        },
        "by_language": {
            lang: {
                "total": len(rows),
                "correct": sum(1 for r in rows if r["correct"]),
                "accuracy": round(sum(1 for r in rows if r["correct"]) / len(rows) * 100, 1) if rows else 0,
            }
            for lang, rows in by_lang.items()
        },
        "total_llm_calls": total_calls,
        "total_tokens": total_tokens,
        "avg_tokens_per_ticket": round(total_tokens / total, 0) if total else 0,
        "avg_latency_sec": round(total_latency / total, 2) if total else 0,
        "total_runtime_sec": round(total_latency, 1),
        "estimated_cost_usd": round(cost, 4),
        "cost_per_ticket_cents": round(cost * 100 / total, 2) if total else 0,
    }


def print_comparison(patterns: list):
    """Print a console-friendly comparison table."""
    p1, p2, p3 = patterns

    def row(label, val1, val2, val3):
        print(f"  {label:30s} {val1:>15s} {val2:>15s} {val3:>15s}")

    def fmt_pct(v):
        return f"{v}%"

    def fmt_int(v):
        return f"{v:,}"

    def fmt_float(v, suffix=""):
        return f"{v}{suffix}"

    print()
    print("=" * 80)
    print("THREE-PATTERN COMPARISON — Anthropic Building Effective Agents")
    print("=" * 80)
    print()
    print(f"  {'METRIC':30s} {'Pattern 1':>15s} {'Pattern 2':>15s} {'Pattern 3':>15s}")
    print(f"  {'':30s} {'Chaining':>15s} {'Routing':>15s} {'Pure Agent':>15s}")
    print("  " + "-" * 76)

    # Accuracy
    row("Overall Accuracy",
        fmt_pct(p1["overall_accuracy"]) if p1 else "—",
        fmt_pct(p2["overall_accuracy"]) if p2 else "—",
        fmt_pct(p3["overall_accuracy"]) if p3 else "—")

    print()
    print("  Accuracy by Tier:")
    for tier in ["easy", "medium", "hard"]:
        row(f"  {tier.upper():28s}",
            fmt_pct(p1["by_tier"][tier]["accuracy"]) if p1 else "—",
            fmt_pct(p2["by_tier"][tier]["accuracy"]) if p2 else "—",
            fmt_pct(p3["by_tier"][tier]["accuracy"]) if p3 else "—")

    print()
    print("  Cost & Performance:")
    row("LLM Calls (total)",
        fmt_int(p1["total_llm_calls"]) if p1 else "—",
        fmt_int(p2["total_llm_calls"]) if p2 else "—",
        fmt_int(p3["total_llm_calls"]) if p3 else "—")
    row("Tokens (total)",
        fmt_int(p1["total_tokens"]) if p1 else "—",
        fmt_int(p2["total_tokens"]) if p2 else "—",
        fmt_int(p3["total_tokens"]) if p3 else "—")
    row("Avg tokens/ticket",
        fmt_int(int(p1["avg_tokens_per_ticket"])) if p1 else "—",
        fmt_int(int(p2["avg_tokens_per_ticket"])) if p2 else "—",
        fmt_int(int(p3["avg_tokens_per_ticket"])) if p3 else "—")
    row("Avg latency/ticket",
        fmt_float(p1["avg_latency_sec"], "s") if p1 else "—",
        fmt_float(p2["avg_latency_sec"], "s") if p2 else "—",
        fmt_float(p3["avg_latency_sec"], "s") if p3 else "—")
    row("Cost (USD, 100 tkt)",
        f"${p1['estimated_cost_usd']:.4f}" if p1 else "—",
        f"${p2['estimated_cost_usd']:.4f}" if p2 else "—",
        f"${p3['estimated_cost_usd']:.4f}" if p3 else "—")
    row("Cost/ticket (¢)",
        f"{p1['cost_per_ticket_cents']:.3f}¢" if p1 else "—",
        f"{p2['cost_per_ticket_cents']:.3f}¢" if p2 else "—",
        f"{p3['cost_per_ticket_cents']:.3f}¢" if p3 else "—")

    print()
    print("=" * 80)
    print()


def production_extrapolation(patterns: list):
    """Print extrapolation to 1M tickets/month — Barry Zhang's framing."""
    p1, p2, p3 = patterns
    if not (p1 and p3):
        return

    print("=" * 80)
    print("PRODUCTION EXTRAPOLATION — 1 Million Tickets/Month")
    print("=" * 80)
    print()
    print("  Per Barry Zhang (Anthropic, AI Engineer Summit 2025):")
    print("  'Customer support at scale = 1M tickets/month'")
    print()

    scale = 10_000  # multiply 100-ticket cost by 10K to get 1M cost
    p1_monthly = p1["estimated_cost_usd"] * scale
    p3_monthly = p3["estimated_cost_usd"] * scale
    delta = p3_monthly - p1_monthly

    print(f"  Pattern 1 (Workflow):   ${p1_monthly:>12,.2f} / month")
    if p2:
        p2_monthly = p2["estimated_cost_usd"] * scale
        print(f"  Pattern 2 (Routing):    ${p2_monthly:>12,.2f} / month")
    print(f"  Pattern 3 (Pure Agent): ${p3_monthly:>12,.2f} / month")
    print(f"  ────────────────────────────────────")
    print(f"  Delta (P3 − P1):        ${delta:>12,.2f} / month")
    print(f"  Delta (P3 − P1):        ${delta * 12:>12,.2f} / year")
    print()
    print("  This is the 'token economy' Barry Zhang warned about.")
    print("=" * 80)
    print()


def main():
    print()
    print("Loading results...")

    p1_raw = load_results("workflow_results.csv")
    p2_raw = load_results("routing_results.csv")
    p3_raw = load_results("agent_results.csv")

    p1 = analyze_pattern("Pattern 1 - Prompt Chaining", p1_raw)
    p2 = analyze_pattern("Pattern 2 - Routing", p2_raw)
    p3 = analyze_pattern("Pattern 3 - Pure Agent", p3_raw)

    # Save combined summary for dashboard
    combined = {
        "patterns": {
            "pattern_1_prompt_chaining": p1,
            "pattern_2_routing": p2,
            "pattern_3_pure_agent": p3,
        },
        "model": "claude-haiku-4-5-20251001",
        "dataset_size": 100,
        "tier_breakdown": {"easy": 60, "medium": 25, "hard": 15},
        "pricing_note": (
            "Haiku 4.5 pricing: $1/M input + $5/M output. "
            f"Blended estimate at {INPUT_RATIO:.0%} input / {OUTPUT_RATIO:.0%} output."
        ),
    }

    with open("combined_summary.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    # Print comparison
    print_comparison([p1, p2, p3])
    production_extrapolation([p1, p2, p3])

    print(f"Combined summary saved to: combined_summary.json")
    print(f"Use this file as input for the HTML dashboard.")
    print()


if __name__ == "__main__":
    main()
