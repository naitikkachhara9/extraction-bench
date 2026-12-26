"""Run the frozen routing policies on measured attempts. No live calls."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from benchmark import classify
from q_learning import Check, QTable, state
from routing import MAX_CALLS, Action, allowed
from simulate import POLICIES
from synthetic import CALLS

STUDY = Path(__file__).with_name("filing_study.json")
FIELDS = (
    "revenue",
    "other_income",
    "total_income",
    "materials",
    "purchases",
    "inventory",
    "employees",
    "finance",
    "depreciation",
    "expenses",
    "pbt",
    "pat",
)


def frozen_table(path):
    data = path.read_bytes()
    saved = json.loads(data)
    if (
        saved["state_fields"]
        != ["blurry", "unusual_layout", "check", "remaining", "last_read"]
        or saved["actions"] != [a.name for a in Action]
        or saved["checks"] != [c.name for c in Check]
        or saved["last_reads"] != [c[0] for c in CALLS.values()]
    ):
        raise ValueError("Incompatible snapshot encoding.")
    agent = QTable()
    for row in saved["cells"]:
        idx = (*row["state"], row["action"])
        if (
            len(idx) != agent.q.ndim
            or any(
                type(i) is not int or not 0 <= i < n
                for i, n in zip(idx, agent.q.shape, strict=True)
            )
            or type(row["visits"]) is not int
            or row["visits"] < 1
            or not math.isfinite(row["q"])
            or agent.visits[idx]
        ):
            raise ValueError("Invalid or duplicate table entry.")
        agent.visits[idx], agent.q[idx] = row["visits"], row["q"]
    if not agent.visits.any():
        raise ValueError("Empty Q-table.")
    agent.q.flags.writeable = agent.visits.flags.writeable = False
    return agent, hashlib.sha256(data).hexdigest()


def route(first, flags, policy, retry, agent=None):
    """Only observable diagnostics reach the policy. Score after every route closes."""
    current = first
    trace = []
    last = 0
    for remaining in reversed(range(MAX_CALLS)):
        obs = {**flags, **current["checks"], "remaining": remaining, "last_read": last}
        moves = allowed(obs)
        action = policy(obs.copy())
        if action not in moves:
            raise ValueError("Policy violated validation or retry budget.")
        step = {"read": current["id"], "observation": obs, "action": action.name}
        if agent is not None:
            key = state(obs)
            step["q"] = {
                a.name: round(float(agent.q[key][a]), 4)
                if agent.visits[key][a]
                else None
                for a in moves
            }
        trace.append(step)
        if action in (Action.REVIEW, Action.ACCEPT):
            return trace
        current = retry(action, current, len(trace))
        if current is None:
            return trace  # Missing evidence is neither a review nor a successful retry.
        last = int(action)
    raise RuntimeError("No terminal action after final read.")


def run_policies(first, flags, retry, agent):
    return {
        name: route(
            first, flags, policy, retry, agent if name == "Q-learning" else None
        )
        for name, policy in {**POLICIES, "Q-learning": agent.greedy}.items()
    }


def grade(expected, read):
    status, states = classify(expected, {"fields": read["fields"]})
    return {
        "matches": sum(v == "match" for v in states.values()),
        "exact": status == "success",
        "differences": [
            {"cell": k, "reference": expected[k], "extracted": read["fields"].get(k)}
            for k, v in states.items()
            if v != "match"
        ],
    }


def outcome(case, trace):
    last = trace[-1]
    if last["action"] == "REVIEW":
        return "review"
    if last["action"] != "ACCEPT":
        return "unobserved"
    read = case["reads"][last["read"]]
    return "correct" if grade(case["expected"], read)["exact"] else "incorrect"


def summarize_study(cases):
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Use distinct filings.")
    totals = []
    for name in (*POLICIES, "Q-learning"):
        traces = [c["routes"][name] for c in cases]
        outcomes = Counter(outcome(c, t) for c, t in zip(cases, traces, strict=True))
        final = [
            grade(c["expected"], c["reads"][t[-1]["read"]])
            for c, t in zip(cases, traces, strict=True)
        ]
        # Equal opportunity for each policy to make one retry. A policy that
        # stops immediately retains its first read. Missing branches stay unknown.
        comparable = []
        for case, trace in zip(cases, traces, strict=True):
            if len(trace) == 1 and trace[0]["action"] not in ("ACCEPT", "REVIEW"):
                break
            key = trace[min(1, len(trace) - 1)]["read"]
            comparable.append(grade(case["expected"], case["reads"][key])["matches"])
        retries = [
            c["reads"][s["read"]]
            for c, t in zip(cases, traces, strict=True)
            for s in t[1:]
        ]
        totals.append(
            {
                "policy": name,
                **{
                    k: outcomes[k]
                    for k in ("correct", "incorrect", "review", "unobserved")
                },
                "matches": sum(f["matches"] for f in final),
                "after_one_retry": sum(comparable)
                if len(comparable) == len(cases)
                else None,
                "total": sum(len(c["expected"]) for c in cases),
                "reads": len(cases) + len(retries),
                "retry_ms": sum(r["latency_ms"] for r in retries),
                "retry_tokens": sum(r["tokens"] for r in retries)
                if all(r.get("tokens") is not None for r in retries)
                else None,
            }
        )
    return totals


def replay(case, agent):
    """A different policy may request an uncaptured path. Never invent a response."""

    def retry(action, current, _attempt):
        return case["reads"].get(f"{current['id']}/{action.name}")

    return run_policies(case["reads"]["initial"], case["flags"], retry, agent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument(
        "--table", type=Path, help="re-run all decisions with a saved Q-table"
    )
    args = parser.parse_args()
    study = json.loads(args.study.read_text(encoding="utf-8"))
    cases = study["cases"]
    if args.table:
        agent, digest = frozen_table(args.table)
        for case in cases:
            routes = replay(case, agent)
            if digest == study["snapshot_sha256"] and routes != case["routes"]:
                raise ValueError("Replay differs from recorded decisions.")
            case["routes"] = routes
    print("Real filings | last observed values include cases sent to review")
    print(json.dumps(summarize_study(cases), indent=2))
    for case in cases:
        steps = case["routes"]["Q-learning"]
        print(
            case["company"],
            " -> ".join(t["action"] for t in steps),
            outcome(case, steps),
        )
    print("Provider request failures:", len(study["request_failures"]))


if __name__ == "__main__":
    main()
