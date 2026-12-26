"""Train on generated statements, then freeze the table for a paired comparison."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from q_learning import Check, QTable
from routing import Action, ExtractionEnv
from simulate import POLICIES, compare
from synthetic import CALLS

# The guided exercises (seeds 3, 5, 7) stay separate from all three samples.
VALIDATION = range(100_000, 100_256)
TEST_START = 200_000
TEST_SIZE = 2_000


@dataclass(frozen=True)
class Settings:
    episodes: int = 30_000
    seed: int = 42
    alpha: float = 0.2
    gamma: float = 1.0
    epsilon_start: float = 0.8
    epsilon_end: float = 0.05

    def __post_init__(self):
        if not 1 <= self.episodes <= 1_000_000 or self.seed < 0:
            raise ValueError("Use 1 to 1,000,000 episodes and a non-negative seed.")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Use 0 <= epsilon_end <= epsilon_start <= 1.")

    @property
    def train_start(self):
        return (self.seed + 1) * 1_000_000

    def epsilon(self, index):
        """Linearly reduce the chance of a random legal action during training."""
        fraction = index / max(1, self.episodes - 1)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)


def validation_return(agent):
    """Score a frozen policy on the same small set at each checkpoint."""
    env = ExtractionEnv()
    score = 0.0
    for seed in VALIDATION:
        obs, _ = env.reset(seed=seed)
        while True:
            obs, reward, terminated, truncated, _ = env.step(agent.greedy(obs))
            score += reward
            if terminated or truncated:
                break
    return score / len(VALIDATION)


def train(settings=Settings()):
    env = ExtractionEnv()
    agent = QTable(settings.alpha, settings.gamma)
    rng = np.random.default_rng(settings.seed)
    history = []
    window_total = 0.0
    last_checkpoint = 0
    interval = max(1, settings.episodes // 15)

    for i in range(settings.episodes):
        obs, _ = env.reset(seed=settings.train_start + i)
        epsilon = settings.epsilon(i)
        while True:
            action = agent.choose(obs, epsilon, rng)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated)
            window_total += reward
            obs = next_obs
            if terminated or truncated:
                break

        completed = i + 1
        if completed % interval == 0 or completed == settings.episodes:
            history.append(
                {
                    "episodes": completed,
                    "epsilon": epsilon,
                    "training_return": window_total / (completed - last_checkpoint),
                    "validation_return": validation_return(agent),
                }
            )
            last_checkpoint = completed
            window_total = 0.0
    return agent, history


def evaluate(agent, documents=TEST_SIZE):
    if not 1 <= documents <= 100_000:
        raise ValueError("Use 1 to 100,000 test documents.")
    policies = {**POLICIES, "Q-learning": agent.greedy}
    return compare(TEST_START, documents, policies=policies)


def snapshot(agent, settings, history, reports):
    """Portable JSON with readable, visited state-action pairs and run settings."""
    cells = []
    for index in np.argwhere(agent.visits):
        *key, action = index.tolist()
        cell = (*key, action)
        cells.append(
            {
                "state": key,
                "action": action,
                "visits": int(agent.visits[cell]),
                "q": float(agent.q[cell]),
            }
        )
    return {
        "settings": asdict(settings),
        "state_fields": ["blurry", "unusual_layout", "check", "remaining", "last_read"],
        "checks": [check.name for check in Check],
        "last_reads": [name for name, _, _ in CALLS.values()],
        "actions": [action.name for action in Action],
        "train_start": settings.train_start,
        "cells": cells,
        "history": history,
        "test_start": TEST_START,
        "reports": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=Settings.episodes)
    parser.add_argument("--seed", type=int, default=Settings.seed)
    parser.add_argument("--alpha", type=float, default=Settings.alpha)
    parser.add_argument("--gamma", type=float, default=Settings.gamma)
    parser.add_argument("--epsilon-start", type=float, default=Settings.epsilon_start)
    parser.add_argument("--epsilon-end", type=float, default=Settings.epsilon_end)
    parser.add_argument(
        "--save", type=Path, help="write Q-table and metrics to new JSON"
    )
    parser.add_argument(
        "--export", type=Path, help="write paired benchmark records to new JSON"
    )
    args = vars(parser.parse_args())
    save, export = args.pop("save"), args.pop("export")
    if save and export and save.resolve() == export.resolve():
        parser.error("Use separate files for the table and paired records.")
    if any(path and path.exists() for path in (save, export)):
        parser.error("Output paths must be new files.")
    try:
        settings = Settings(**args)
        agent, history = train(settings)
    except ValueError as exc:
        parser.error(str(exc))
    print(
        "Synthetic training | episodes   epsilon   training return   validation return"
    )
    for item in history:
        print(
            f"{item['episodes']:29} {item['epsilon']:9.3f}"
            f"{item['training_return']:18.3f} {item['validation_return']:19.3f}"
        )
    rows, reports = evaluate(agent)
    print(
        f"\nFrozen policies | {TEST_SIZE} paired synthetic test documents | simulated costs"
    )
    for r in reports:
        print(
            f"{r['policy']}: {r['correct']} correct accepts, {r['incorrect']} wrong accepts, "
            f"{r['review']} reviews, {r['calls']} calls, ${r['total_usd']:.3f}, "
            f"p95 {r['p95_ms']} ms, mean return {r['mean_return']:.4f}"
        )
    if save:
        with save.open("x", encoding="utf-8") as f:
            json.dump(snapshot(agent, settings, history, reports), f, indent=2)
    if export:
        with export.open("x", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
