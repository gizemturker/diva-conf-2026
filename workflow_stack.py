"""
workflow_stack.py
=================
Anthropic "Building Effective Agents" — Pattern 1: Prompt Chaining

Deterministic pipeline + 2 LLM calls for customer support ticket triage.

Architecture:
  Ticket → [Deterministic] Edge case detection
         → [LLM] Intent + Confidence
         → [Deterministic] Confidence Gate (<0.85 → escalate_to_human)
         → [Deterministic] Routing Table (intent → action)
         → [LLM] Response (only if not escalated)
         → Output

Key advantages over Pattern 3 (Pure Agent):
- Maximum 2 LLM calls (often only 1) vs 5
- Hard fallback (escalate_to_human) when confidence < threshold
- Deterministic intent→action routing (Python dict, not an LLM call)
- Edge cases route to humans by design (a SUCCESS, not a failure)

Cost per 100 tickets: ~$0.10-0.20 (Haiku 4.5)
"""

import os
import json
import time
import re
import csv
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
MODEL = "claude-haiku-4-5-20251001"

INTENT_LABELS = [
    "order_status", "refund_request", "password_reset", "product_inquiry",
    "shipping_issue", "technical_support", "account_update",
    "subscription_change", "billing_dispute", "complaint", "general_inquiry"
]

# ============================================================================
# DETERMINISTIC: Routing Table (no LLM)
# Intent → Action mapping. Same input = same output.
# ============================================================================
ROUTING_TABLE = {
    "order_status": "route_to_shipping",
    "shipping_issue": "route_to_shipping",
    "refund_request": "route_to_returns",
    "password_reset": "route_to_technical",
    "technical_support": "route_to_technical",
    "billing_dispute": "route_to_billing",
    "subscription_change": "route_to_billing",
    "account_update": "route_to_general",
    "product_inquiry": "route_to_general",
    "complaint": "escalate_to_human",
    "general_inquiry": "request_more_info",
}

CONFIDENCE_THRESHOLD = 0.85


def detect_edge_cases(subject: str, body: str) -> list:
    """Return list of edge case flags. Used to force escalation."""
    flags = []
    text = f"{subject} {body}".lower()

    # Code-switching: Turkish + English in same ticket
    has_turkish = bool(re.search(r"[şğüöçı]", text))
    has_english_words = bool(re.search(r"\b(the|order|please|refund|help|with|for)\b", text))
    if has_turkish and has_english_words:
        flags.append("code_switching")

    # Multi-issue indicators
    multi_issue_patterns = [
        r"\b(also|plus|and also|ayrıca|hem.*hem|bir de)\b",
        r"\(1\).*\(2\)",
        r"two\s+(problems|issues|things)",
        r"birden fazla|iki konu|üç konu",
    ]
    if any(re.search(p, text) for p in multi_issue_patterns):
        flags.append("multi_issue")

    # Sarcasm / passive-aggressive markers
    sarcasm_markers = [
        "great service", "fantastic experience", "incredibly helpful",
        "tebrikler", "harika", "süper",
        "just out of curiosity", "asking for a friend",
    ]
    if any(m in text for m in sarcasm_markers):
        negative_signals = ["dispute", "rejected", "never", "still", "11 days", "14 days",
                            "hala", "günlerdir", "haftalardır", "twitter"]
        if any(n in text for n in negative_signals):
            flags.append("sarcasm")

    # Contradictions
    if (("refund" in text and "keep" in text) or
        ("iptal" in text and "devam" in text) or
        ("hem cancel" in text and "ama" in text)):
        flags.append("contradiction")

    # Very short / vague
    if len(body.split()) < 8:
        flags.append("partial_info")

    return flags


def llm_call(system_prompt: str, user_prompt: str, max_tokens: int = 200):
    """Single LLM call. Returns (text, tokens_used)."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text = response.content[0].text.strip()
    tokens = response.usage.input_tokens + response.usage.output_tokens
    return text, tokens


# ============================================================================
# LLM CALL #1 — Intent Classification with confidence
# ============================================================================
def classify_intent_with_confidence(subject: str, body: str):
    """Return (intent, confidence, tokens)."""
    system = f"""You classify customer support tickets.
Return ONLY a JSON object with two keys:
  - "intent": one of [{', '.join(INTENT_LABELS)}]
  - "confidence": a float 0.0-1.0 (how certain you are)

If the ticket is ambiguous, multi-intent, sarcastic, contradictory, or in mixed language, give LOW confidence (below 0.85).
Return ONLY the JSON, no fences, no explanation."""
    user = f"Subject: {subject}\n\nBody: {body}"

    text, tokens = llm_call(system, user, max_tokens=80)

    try:
        text = text.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(text)
        intent = parsed.get("intent", "general_inquiry").lower().strip()
        confidence = float(parsed.get("confidence", 0.5))
        return intent, confidence, tokens
    except (json.JSONDecodeError, ValueError, KeyError):
        return "general_inquiry", 0.0, tokens


# ============================================================================
# LLM CALL #2 — Response generation (only if not escalated)
# ============================================================================
def generate_response(body: str, intent: str, action: str):
    """Generate a customer-facing response. Returns (text, tokens)."""
    system = f"""You write brief professional customer support replies (2-3 sentences).
Match the customer's language (English or Turkish). Use this context:
- Intent: {intent}
- Action being taken: {action}"""
    user = f"Ticket: {body}\n\nReply:"
    return llm_call(system, user, max_tokens=120)


# ============================================================================
# ORCHESTRATOR — runs workflow on a single ticket
# ============================================================================
def process_ticket(ticket: dict) -> dict:
    """Run the workflow pipeline on one ticket."""
    start = time.time()
    total_tokens = 0
    llm_calls = 0
    intent = None
    confidence = None
    action = None
    edge_flags = []
    escalated_reason = None
    error = None
    response_preview = None

    try:
        # ─── DETERMINISTIC: Edge case detection ───
        edge_flags = detect_edge_cases(ticket["subject"], ticket["body"])

        # If hard edge cases detected, escalate immediately (zero LLM calls)
        hard_flags = {"contradiction", "multi_issue", "sarcasm"}
        if any(f in hard_flags for f in edge_flags):
            intent = "complaint"
            action = "escalate_to_human"
            confidence = 0.0
            escalated_reason = f"edge_case: {', '.join(edge_flags)}"
        else:
            # ─── LLM CALL #1: Intent classification ───
            intent, confidence, t = classify_intent_with_confidence(
                ticket["subject"], ticket["body"]
            )
            total_tokens += t
            llm_calls += 1

            # ─── DETERMINISTIC: Confidence gate ───
            if confidence < CONFIDENCE_THRESHOLD:
                action = "escalate_to_human"
                escalated_reason = f"low_confidence: {confidence:.2f}"
            else:
                # ─── DETERMINISTIC: Routing table lookup ───
                action = ROUTING_TABLE.get(intent, "escalate_to_human")

                # ─── LLM CALL #2: Response drafting (only for clear, routable cases) ───
                if action not in ("escalate_to_human", "request_more_info"):
                    text, t = generate_response(ticket["body"], intent, action)
                    total_tokens += t
                    llm_calls += 1
                    response_preview = text[:120]

    except Exception as e:
        error = str(e)
        action = "escalate_to_human"  # fail-safe

    elapsed = time.time() - start

    return {
        "id": ticket["id"],
        "predicted_intent": intent,
        "predicted_action": action,
        "ground_truth_action": ticket["action"],
        "tier": ticket["tier"],
        "intent": ticket["intent"],
        "language": ticket["language"],
        "confidence": confidence,
        "edge_flags": ",".join(edge_flags) if edge_flags else "",
        "escalated_reason": escalated_reason or "",
        "tokens": total_tokens,
        "llm_calls": llm_calls,
        "latency_sec": round(elapsed, 3),
        "correct": (action == ticket["action"]) if action else False,
        "error": error or "",
    }


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 60)
    print("PATTERN 1 (PROMPT CHAINING) — Anthropic Building Effective Agents")
    print("=" * 60)
    print(f"Model: {MODEL}")
    print(f"Architecture: Edge gate + Intent+Confidence + Routing table + Response")
    print(f"Max LLM calls per ticket: 2 (often 1 or 0 due to early exits)")
    print("=" * 60)
    print()

    with open("tickets.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        tickets = list(reader)

    print(f"Loaded {len(tickets)} tickets\n")

    results = []
    start_total = time.time()

    for i, ticket in enumerate(tickets, 1):
        result = process_ticket(ticket)
        results.append(result)

        status = "✓" if result["correct"] else "✗"
        intent = result["predicted_intent"] or "ERROR"
        action = result["predicted_action"] or "ERROR"
        flags = result["edge_flags"] or "-"
        print(f"[{i:3d}/{len(tickets)}] {status} {ticket['id']} "
              f"({ticket['tier']:6s}) "
              f"→ {intent:25s} "
              f"→ {action:20s} "
              f"(GT: {ticket['action']}) "
              f"[{result['llm_calls']}c {result['tokens']}t {result['latency_sec']:.2f}s]")

    total_runtime = time.time() - start_total

    # Save results
    with open("workflow_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "predicted_intent", "predicted_action", "ground_truth_action",
            "tier", "intent", "language", "confidence", "edge_flags",
            "escalated_reason", "tokens", "llm_calls", "latency_sec",
            "correct", "error"
        ])
        writer.writeheader()
        writer.writerows(results)

    # Summary
    total_calls = sum(r["llm_calls"] for r in results)
    total_tokens = sum(r["tokens"] for r in results)
    total_latency_sum = sum(r["latency_sec"] for r in results)
    successes = sum(1 for r in results if r["correct"])

    by_tier = {"easy": [], "medium": [], "hard": []}
    for r in results:
        by_tier[r["tier"]].append(r)

    print()
    print("=" * 60)
    print("PATTERN 1 (PROMPT CHAINING) — RESULTS")
    print("=" * 60)
    print(f"Overall:    {successes}/{len(results)} = {successes/len(results)*100:.1f}%")
    for tier in ["easy", "medium", "hard"]:
        t = by_tier[tier]
        if t:
            ok = sum(1 for r in t if r["correct"])
            print(f"  {tier.upper():7s}: {ok}/{len(t)} = {ok/len(t)*100:.1f}%")
    print()
    print(f"LLM calls:        {total_calls}")
    print(f"Total tokens:     {total_tokens}")
    print(f"Avg tokens/tkt:   {total_tokens/len(results):.0f}")
    print(f"Avg latency:      {total_latency_sum/len(results):.2f}s per ticket")
    print(f"Total runtime:    {total_runtime:.1f}s")
    print("=" * 60)

    # Summary JSON for dashboard
    summary = {
        "pattern": "Pattern 1 - Prompt Chaining",
        "model": MODEL,
        "total_tickets": len(results),
        "overall_accuracy": round(successes / len(results) * 100, 1),
        "by_tier": {
            tier: {
                "total": len(by_tier[tier]),
                "correct": sum(1 for r in by_tier[tier] if r["correct"]),
                "accuracy": round(sum(1 for r in by_tier[tier] if r["correct"]) / len(by_tier[tier]) * 100, 1)
                            if by_tier[tier] else 0
            }
            for tier in ["easy", "medium", "hard"]
        },
        "total_llm_calls": total_calls,
        "total_tokens": total_tokens,
        "avg_tokens_per_ticket": round(total_tokens / len(results), 0),
        "avg_latency_sec": round(total_latency_sum / len(results), 2),
        "total_runtime_sec": round(total_runtime, 1),
    }

    with open("workflow_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Detailed results: workflow_results.csv")
    print(f"Summary JSON:     workflow_summary.json")


if __name__ == "__main__":
    main()
