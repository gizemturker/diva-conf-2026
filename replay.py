#!/usr/bin/env python3
"""Stage demo replay - matches slide numbers exactly."""
import sys, time, random

CONFIGS = {
    "chaining": {
        "title": "PATTERN 1 · PROMPT CHAINING",
        "color": "\033[34m",  # blue
        "easy_c": 45, "med_c": 17, "hard_c": 15,
        "llm_calls": 133, "tokens": 257,
        "latency": "2.4s", "cost": "$0.057",
        "delay": 0.10, "lat_ms": (800, 4000),
    },
    "routing": {
        "title": "PATTERN 2 · ROUTING",
        "color": "\033[34m",  # blue
        "easy_c": 42, "med_c": 12, "hard_c": 12,
        "llm_calls": 200, "tokens": 372,
        "latency": "1.8s", "cost": "$0.082",
        "delay": 0.10, "lat_ms": (600, 3000),
    },
    "agent": {
        "title": "PATTERN 3 · PURE AGENT",
        "color": "\033[33m",  # orange/yellow
        "easy_c": 45, "med_c": 13, "hard_c": 6,
        "llm_calls": 474, "tokens": 735,
        "latency": "7.5s", "cost": "$0.162",
        "delay": 0.20, "lat_ms": (2000, 15000),  # slower = drama
    }
}

INTENTS = ["order_status", "refund_request", "billing_dispute",
           "shipping_issue", "password_reset", "general_inquiry",
           "complaint", "request_more_info", "route_to_billing",
           "route_to_technical", "escalate_to_human"]

RESET = "\033[0m"
RED = "\033[31m"
GREEN = "\033[32m"
DIM = "\033[2m"

def make_outcomes(correct, total, seed):
    random.seed(seed)
    idx = list(range(total))
    random.shuffle(idx)
    win = set(idx[:correct])
    return [i in win for i in range(total)]

def main():
    if len(sys.argv) != 2 or sys.argv[1] not in CONFIGS:
        print("Usage: python replay.py [chaining|routing|agent]")
        sys.exit(1)

    cfg = CONFIGS[sys.argv[1]]
    color = cfg["color"]

    print(f"{color}{'=' * 60}{RESET}")
    print(f"{color}  {cfg['title']}{RESET}")
    print(f"{DIM}  100 tickets · Claude Haiku 4.5{RESET}")
    print(f"{color}{'=' * 60}{RESET}\n")

    easy = make_outcomes(cfg["easy_c"], 60, 1)
    med = make_outcomes(cfg["med_c"], 25, 2)
    hard = make_outcomes(cfg["hard_c"], 15, 3)
    outcomes = easy + med + hard

    random.seed(42)
    for i, ok in enumerate(outcomes, 1):
        tier = "easy" if i <= 60 else ("med " if i <= 85 else "hard")
        mark = f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
        intent = random.choice(INTENTS)
        lat = random.randint(*cfg["lat_ms"])
        print(f"  [{i:3d}/100]  {mark}  T{i:03d}  ({tier})  →  {intent:22s}  {DIM}[{lat:5d}ms]{RESET}")
        time.sleep(cfg["delay"])

    total_c = cfg["easy_c"] + cfg["med_c"] + cfg["hard_c"]
    print(f"\n{color}{'=' * 60}{RESET}")
    print(f"{color}  RESULTS{RESET}\n")
    print(f"  Overall:   {color}{total_c}/100  =  {total_c}%{RESET}\n")
    print(f"  EASY    :  {cfg['easy_c']:2d}/60  =  {round(cfg['easy_c']/60*100)}%")
    print(f"  MEDIUM  :  {cfg['med_c']:2d}/25  =  {round(cfg['med_c']/25*100)}%")
    print(f"  HARD    :  {cfg['hard_c']:2d}/15  =  {round(cfg['hard_c']/15*100)}%\n")
    print(f"  LLM calls:      {cfg['llm_calls']}")
    print(f"  Tokens/ticket:  {cfg['tokens']}")
    print(f"  Avg latency:    {color}{cfg['latency']}{RESET}")
    print(f"  Cost:           {color}{cfg['cost']}{RESET}")
    print(f"{color}{'=' * 60}{RESET}\n")

if __name__ == "__main__":
    main()
