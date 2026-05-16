"""
routing_stack.py
Anthropic "Building Effective Agents" - Pattern 2: Routing

For: Diva Conf 2026 talk - "Agent or Workflow? Matching the Right Tool to the Right Job"
Author: Gizem Türker

Architecture (per Anthropic spec):
    Step 1: Router LLM classifies the ticket into ONE of 5 domains
    Step 2: Domain-specific specialist LLM decides the action
    
    Total: 2 LLM calls per ticket
    
Differs from Pattern 1 (Prompt Chaining) in workflow_stack.py:
    - Pattern 1 uses programmatic routing table (Python dict + confidence gate)
    - Pattern 2 uses LLM-classified domain → LLM specialist
    - Both are "workflows" per Anthropic taxonomy

Reference:
    https://anthropic.com/research/building-effective-agents
    https://langchain-ai.github.io/langgraph/tutorials/workflows/
"""

import os
import csv
import time
import json
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()
MODEL = "claude-haiku-4-5-20251001"

# ============================================================
# ROUTER - classifies ticket into one of 5 domains
# ============================================================

ROUTER_SYSTEM = """You are a customer support ticket router.

Classify each ticket into EXACTLY ONE of these 5 domains:

- order: shipping/delivery issues, missing items, wrong items, order tracking, late delivery
- returns: refund requests, return procedures, product complaints, quality issues, damaged items
- billing: payment problems, subscription changes, account charges, invoices, billing disputes
- tech: app/website bugs, login issues, password resets, technical errors, software problems
- general: account updates, general inquiries, information requests, anything else

Respond with ONLY the domain name. One word, lowercase. No explanation, no punctuation."""

VALID_DOMAINS = {"order", "returns", "billing", "tech", "general"}


def route_ticket(ticket):
    """Single LLM call to classify ticket into a domain.
    Returns: (domain, total_tokens)
    """
    response = client.messages.create(
        model=MODEL,
        max_tokens=10,
        system=ROUTER_SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Subject: {ticket['subject']}\nBody: {ticket['body']}"
        }]
    )
    domain = response.content[0].text.strip().lower()
    
    # Sanitize unexpected outputs
    if domain not in VALID_DOMAINS:
        # Try to recover by checking if domain name is contained in response
        for d in VALID_DOMAINS:
            if d in domain:
                domain = d
                break
        else:
            domain = "general"  # safe default
    
    tokens = response.usage.input_tokens + response.usage.output_tokens
    return domain, tokens


# ============================================================
# SPECIALISTS - each has its own focused system prompt
# ============================================================

ORDER_SPECIALIST = """You are an ORDER specialist for customer support.

You handle: shipping delays, missing items, wrong items, delivery issues, order tracking.

Decide the ACTION for each ticket:
- route_to_shipping: standard shipping/delivery question, late delivery, tracking inquiry
- escalate_to_human: missing items, wrong items received, complex order issues, refunds for orders
- request_more_info: ticket is unclear or missing critical information

Respond with ONLY the action name. One word, lowercase. No explanation."""

RETURNS_SPECIALIST = """You are a RETURNS and REFUNDS specialist.

You handle: refund requests, return procedures, product complaints, quality issues.

Decide the ACTION for each ticket:
- route_to_returns: standard refund request, return procedure question
- escalate_to_human: complex disputes, customer complaints requiring judgment, sarcasm or hostile tone, damaged items
- request_more_info: unclear what product or what issue

Respond with ONLY the action name. One word, lowercase. No explanation."""

BILLING_SPECIALIST = """You are a BILLING specialist.

You handle: payment issues, subscriptions, account charges, invoices.

Decide the ACTION for each ticket:
- route_to_billing: standard billing question, subscription change request
- escalate_to_human: disputed charges, complex billing issues, anything involving disputed amounts
- request_more_info: unclear charge or incident

Respond with ONLY the action name. One word, lowercase. No explanation."""

TECH_SPECIALIST = """You are a TECHNICAL SUPPORT specialist.

You handle: app/website bugs, login issues, password resets, technical errors.

Decide the ACTION for each ticket:
- route_to_technical: standard technical issue, bug report, password reset
- escalate_to_human: data loss, complex technical issues, security concerns
- request_more_info: unable to reproduce or unclear technical issue

Respond with ONLY the action name. One word, lowercase. No explanation."""

GENERAL_SPECIALIST = """You are a GENERAL INQUIRY specialist.

You handle: account questions, general inquiries, information requests.

Decide the ACTION for each ticket:
- route_to_general: standard account question, information request
- request_more_info: ambiguous question or missing context
- escalate_to_human: complex requests requiring judgment, sensitive matters
- route_to_returns: ticket is actually about returns/refunds
- route_to_billing: ticket is actually about billing

Respond with ONLY the action name. One word, lowercase. No explanation."""


SPECIALISTS = {
    "order": ORDER_SPECIALIST,
    "returns": RETURNS_SPECIALIST,
    "billing": BILLING_SPECIALIST,
    "tech": TECH_SPECIALIST,
    "general": GENERAL_SPECIALIST,
}

VALID_ACTIONS = {
    "route_to_shipping",
    "route_to_returns",
    "route_to_billing",
    "route_to_technical",
    "route_to_general",
    "escalate_to_human",
    "request_more_info",
}


def specialist_handle(ticket, domain):
    """Domain specialist decides the action.
    Returns: (action, total_tokens)
    """
    response = client.messages.create(
        model=MODEL,
        max_tokens=15,
        system=SPECIALISTS[domain],
        messages=[{
            "role": "user",
            "content": f"Subject: {ticket['subject']}\nBody: {ticket['body']}"
        }]
    )
    action = response.content[0].text.strip().lower()
    
    # Sanitize unexpected outputs
    if action not in VALID_ACTIONS:
        # Try to recover - look for action name in the response
        for a in VALID_ACTIONS:
            if a in action:
                action = a
                break
        else:
            action = "escalate_to_human"  # safe default
    
    tokens = response.usage.input_tokens + response.usage.output_tokens
    return action, tokens


# ============================================================
# MAIN PIPELINE
# ============================================================

def process_ticket(ticket):
    """Run a ticket through Pattern 2 (Routing).
    Returns dict with all observed metrics.
    """
    start = time.time()
    
    # Step 1: Router classifies domain
    domain, router_tokens = route_ticket(ticket)
    
    # Step 2: Specialist decides action
    action, specialist_tokens = specialist_handle(ticket, domain)
    
    elapsed = time.time() - start
    
    return {
        "id": ticket["id"],
        "predicted_domain": domain,
        "predicted_action": action,
        "ground_truth_action": ticket["action"],
        "tier": ticket["tier"],
        "intent": ticket["intent"],
        "language": ticket["language"],
        "tokens": router_tokens + specialist_tokens,
        "llm_calls": 2,
        "latency_sec": round(elapsed, 3),
        "correct": action == ticket["action"],
    }


def main():
    # Load tickets
    with open("tickets.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        tickets = list(reader)
    
    print(f"=" * 60)
    print(f"PATTERN 2 (ROUTING) — Anthropic Building Effective Agents")
    print(f"=" * 60)
    print(f"Model: {MODEL}")
    print(f"Tickets: {len(tickets)}")
    print(f"Architecture: Router LLM → Specialist LLM (2 calls per ticket)")
    print(f"=" * 60)
    print()
    
    results = []
    start_total = time.time()
    
    for i, ticket in enumerate(tickets, 1):
        try:
            result = process_ticket(ticket)
            results.append(result)
            
            status = "✓" if result["correct"] else "✗"
            print(f"[{i:3d}/{len(tickets)}] {status} {ticket['id']} "
                  f"({ticket['tier']:6s}) "
                  f"→ {result['predicted_domain']:8s} "
                  f"→ {result['predicted_action']:20s} "
                  f"(GT: {ticket['action']})")
        except Exception as e:
            print(f"[{i:3d}/{len(tickets)}] ERROR on {ticket['id']}: {e}")
            results.append({
                "id": ticket["id"],
                "predicted_domain": "ERROR",
                "predicted_action": "ERROR",
                "ground_truth_action": ticket["action"],
                "tier": ticket["tier"],
                "intent": ticket["intent"],
                "language": ticket["language"],
                "tokens": 0,
                "llm_calls": 0,
                "latency_sec": 0,
                "correct": False,
            })
    
    total_runtime = time.time() - start_total
    
    # Save detailed results
    with open("routing_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "predicted_domain", "predicted_action", "ground_truth_action",
            "tier", "intent", "language", "tokens", "llm_calls", "latency_sec", "correct"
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
    print(f"=" * 60)
    print(f"PATTERN 2 (ROUTING) — RESULTS")
    print(f"=" * 60)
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
    print(f"=" * 60)
    print(f"Detailed results saved to: routing_results.csv")
    print()
    
    # Save summary as JSON for the dashboard
    summary = {
        "pattern": "Pattern 2 - Routing",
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
    
    with open("routing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"Summary saved to: routing_summary.json")


if __name__ == "__main__":
    main()
