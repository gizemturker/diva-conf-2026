"""
agent_stack.py
==============
Anthropic "Building Effective Agents" — Pattern 6: Pure Agent

5-step naive agent chain for customer support ticket triage.

Architecture:
  Ticket → [LLM] Intent → [LLM] Entities → [LLM] Policy
         → [LLM] Response → [LLM] Action → Output

Each step is an independent LLM call. No deterministic fallback,
no confidence thresholds, no inter-step validation, no edge-case detection.
This is a deliberately naive implementation — the kind of "first-pass
agent stack" most engineers ship before realizing the reliability math.

Math: with ~0.85 per-step success rate × 5 steps = 0.44 chain reliability.

Cost per 100 tickets: ~$0.50-1.00 (Haiku 4.5)
"""

import os
import json
import time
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

ACTION_LABELS = [
    "route_to_billing", "route_to_technical", "route_to_returns",
    "route_to_shipping", "route_to_general", "escalate_to_human",
    "request_more_info"
]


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
# STEP 1 — Intent Classification
# ============================================================================
def step1_classify_intent(subject: str, body: str):
    system = f"""You are a customer support intent classifier.
Classify the ticket into ONE of these intents: {', '.join(INTENT_LABELS)}.
Respond with ONLY the intent label, no explanation."""
    user = f"Subject: {subject}\n\nBody: {body}\n\nIntent:"
    text, tokens = llm_call(system, user, max_tokens=20)
    intent = text.split()[0].lower().strip(".,!?:;")
    return intent, tokens


# ============================================================================
# STEP 2 — Entity Extraction
# ============================================================================
def step2_extract_entities(body: str):
    system = """You extract entities from customer support tickets.
Return a JSON object with these keys (use null if not present):
- order_number (string, e.g., "#4521")
- email (string)
- urgency (one of: low, medium, high)

Return ONLY the JSON, no markdown fences, no explanation."""
    user = f"Ticket: {body}\n\nEntities:"
    text, tokens = llm_call(system, user, max_tokens=150)
    try:
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text), tokens
    except json.JSONDecodeError:
        return {}, tokens


# ============================================================================
# STEP 3 — Policy Matching
# ============================================================================
def step3_match_policy(intent: str, entities: dict):
    system = """You match customer support tickets to internal policies.
Available policies:
- return_policy
- shipping_policy
- subscription_policy
- account_policy
- technical_policy
- escalation_policy

Respond with ONLY the policy name, no explanation."""
    user = f"Intent: {intent}\nEntities: {json.dumps(entities)}\n\nPolicy:"
    text, tokens = llm_call(system, user, max_tokens=20)
    policy = text.split()[0].lower().strip(".,!?:;")
    return policy, tokens


# ============================================================================
# STEP 4 — Response Drafting
# ============================================================================
def step4_draft_response(body: str, intent: str, policy: str):
    system = f"""You draft customer support responses.
Use the {policy} as your guideline. Write a brief professional reply (2-3 sentences).
Match the customer's language (English or Turkish)."""
    user = f"Ticket: {body}\n\nIntent: {intent}\nPolicy: {policy}\n\nDraft response:"
    text, tokens = llm_call(system, user, max_tokens=200)
    return text, tokens


# ============================================================================
# STEP 5 — Action Selection
# ============================================================================
def step5_select_action(intent: str, policy: str, response_draft: str):
    system = f"""You decide what action to take on customer support tickets.
Available actions: {', '.join(ACTION_LABELS)}.

Respond with ONLY the action label, no explanation."""
    user = f"Intent: {intent}\nPolicy: {policy}\nResponse drafted: {response_draft[:200]}...\n\nAction:"
    text, tokens = llm_call(system, user, max_tokens=20)
    action = text.split()[0].lower().strip(".,!?:;")
    return action, tokens


# ============================================================================
# ORCHESTRATOR — runs all 5 steps for a single ticket
# ============================================================================
def process_ticket(ticket: dict) -> dict:
    """Run the full 5-step agent chain on one ticket."""
    start = time.time()
    total_tokens = 0
    llm_calls = 0
    error = None
    intent = entities = policy = response = action = None

    try:
        intent, t = step1_classify_intent(ticket["subject"], ticket["body"])
        total_tokens += t
        llm_calls += 1

        entities, t = step2_extract_entities(ticket["body"])
        total_tokens += t
        llm_calls += 1

        policy, t = step3_match_policy(intent, entities)
        total_tokens += t
        llm_calls += 1

        response, t = step4_draft_response(ticket["body"], intent, policy)
        total_tokens += t
        llm_calls += 1

        action, t = step5_select_action(intent, policy, response)
        total_tokens += t
        llm_calls += 1

    except Exception as e:
        error = str(e)

    elapsed = time.time() - start

    return {
        "id": ticket["id"],
        "predicted_intent": intent,
        "predicted_action": action,
        "ground_truth_action": ticket["action"],
        "tier": ticket["tier"],
        "intent": ticket["intent"],
        "language": ticket["language"],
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
    print("PATTERN 3 (PURE AGENT) — Anthropic Building Effective Agents")
    print("=" * 60)
    print(f"Model: {MODEL}")
    print(f"Architecture: 5-step LLM chain (Intent → Entities → Policy → Response → Action)")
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
        print(f"[{i:3d}/{len(tickets)}] {status} {ticket['id']} "
              f"({ticket['tier']:6s}) "
              f"→ {intent:25s} "
              f"→ {action:20s} "
              f"(GT: {ticket['action']}) "
              f"[{result['tokens']}t {result['latency_sec']:.2f}s]")

    total_runtime = time.time() - start_total

    # Save results
    with open("agent_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "predicted_intent", "predicted_action", "ground_truth_action",
            "tier", "intent", "language", "tokens", "llm_calls", "latency_sec",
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
    print("PATTERN 3 (PURE AGENT) — RESULTS")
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
        "pattern": "Pattern 3 - Pure Agent",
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

    with open("agent_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Detailed results: agent_results.csv")
    print(f"Summary JSON:     agent_summary.json")


if __name__ == "__main__":
    main()
