"""Compare two fixed policies on paired, synthetic documents without API calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmark import summarize
from routing import Action, ExtractionEnv, allowed


def one_pass(obs):
    return Action.ACCEPT if Action.ACCEPT in allowed(obs) else Action.REVIEW


def rules(obs):
    """A deliberately simple baseline that uses only the current observation."""
    if Action.ACCEPT in allowed(obs):
        return Action.ACCEPT
    if not obs["remaining"] or obs["last_read"] == Action.UPGRADE:
        return Action.REVIEW
    if obs["last_read"] == Action.TARGETED_RETRY or obs["blurry"]:
        return Action.UPGRADE
    if not obs["schema_valid"]:
        return Action.TARGETED_RETRY
    if obs["unusual_layout"]:
        if obs["last_read"] == Action.CHANGE_PROMPT:
            return Action.REVIEW
        return Action.CHANGE_PROMPT
    return Action.TARGETED_RETRY


POLICIES = {"One pass": one_pass, "Retry rules": rules}


def run_episode(env, seed, name, policy):
    obs, _ = env.reset(seed=seed)
    steps = []
    while True:
        action = policy(obs.copy())
        next_obs, reward, done, truncated, info = env.step(action)
        steps.append(
            {
                "observation": obs,
                "action": Action(action).name,
                "blocked": info["blocked"],
                "reward": reward,
                "reward_parts": info["reward_parts"],
            }
        )
        obs = next_obs
        if done or truncated:
            break
    return {
        **env.record(f"synthetic-{seed}", name),
        "steps": steps,
        "return": sum(step["reward"] for step in steps),
    }


def compare(seed, documents, *, policies=None):
    """Give every policy the same initial document and first read for each seed."""
    if seed < 0 or documents < 1:
        raise ValueError("Use a non-negative seed and at least one document.")
    if policies is None:
        policies = POLICIES
    env = ExtractionEnv()
    rows = [
        run_episode(env, i, name, policy)
        for i in range(seed, seed + documents)
        for name, policy in policies.items()
    ]
    reports = []
    for stats in summarize(rows):
        name = stats["system"]
        runs = [row for row in rows if row["system"] == name]
        counts = Counter(row["outcome"] for row in runs)
        accepted = counts["correct"] + counts["incorrect"]
        reports.append(
            {
                "policy": name,
                "correct": counts["correct"],
                "incorrect": counts["incorrect"],
                "review": counts["review"],
                "error_among_accepted": counts["incorrect"] / accepted
                if accepted
                else None,
                "calls": stats["attempts"],
                "total_usd": float(stats["cost_usd"]),
                "p95_ms": int(stats["p95_ms"]),
                "mean_return": sum(row["return"] for row in runs) / documents,
            }
        )
    return rows, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=5, help="first document seed")
    parser.add_argument("--documents", type=int, default=1000)
    parser.add_argument("--export", type=Path, help="write paired JSON to a new file")
    args = parser.parse_args()
    if args.seed < 0 or args.documents < 1:
        parser.error("Use a non-negative seed and at least one document.")
    rows, reports = compare(args.seed, args.documents)
    print(f"Synthetic only | {args.documents} documents | first seed {args.seed}")
    for row in rows[: len(POLICIES)]:
        print(f"\n{row['system']} on {row['document']}")
        for step in row["steps"]:
            print(f"  {step['action']:16} reward {step['reward']:+.4f}")
        print(f"  {row['outcome']:16} return {row['return']:+.4f}")

    print("\nPaired outcomes | costs and latency are simulated model calls only")
    for report in reports:
        error = report["error_among_accepted"]
        error_text = "n/a" if error is None else f"{error:.2%}"
        print(
            f"{report['policy']}: {report['correct']} correct accepts, "
            f"{report['incorrect']} incorrect accepts ({error_text} of accepts), "
            f"{report['review']} reviews, {report['calls']} calls, "
            f"${report['total_usd']:.3f}, p95 {report['p95_ms']} ms, "
            f"mean return {report['mean_return']:.3f}"
        )
    if args.export:
        try:
            with args.export.open("x", encoding="utf-8") as f:
                json.dump(rows, f, indent=2)
        except FileExistsError:
            parser.error(f"Choose a new export path. {args.export} already exists.")


if __name__ == "__main__":
    main()
