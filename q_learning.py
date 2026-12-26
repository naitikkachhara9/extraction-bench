"""Tabular Q-learning. The agent sees only observations, actions and rewards."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from routing import MAX_CALLS, Action, allowed
from synthetic import CALLS


class Check(IntEnum):
    PASSED = 0
    MISSING = 1
    WRONG_TYPE = 2
    UNBALANCED = 3


def state(obs):
    """Pool similar documents. Exact amounts, seeds and answer keys are excluded."""
    if obs["missing"]:
        check = Check.MISSING
    elif not obs["schema_valid"]:
        check = Check.WRONG_TYPE
    elif obs["unbalanced"]:
        check = Check.UNBALANCED
    else:
        check = Check.PASSED
    return (
        obs["blurry"],
        obs["unusual_layout"],
        check,
        obs["remaining"],
        obs["last_read"],
    )


@dataclass(frozen=True)
class Update:
    """One cell, before and after learning from a transition."""

    old: float
    reward: float
    next_best: float
    target: float
    error: float
    rate: float
    new: float


class QTable:
    def __init__(self, alpha=0.2, gamma=1.0):
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("Use 0 < alpha <= 1 and 0 <= gamma <= 1.")
        self.alpha = alpha
        self.gamma = gamma
        # The first five axes form the state. Each row has one column per action.
        shape = (2, 2, len(Check), MAX_CALLS, len(CALLS), len(Action))
        self.q = np.zeros(shape, dtype=float)
        self.visits = np.zeros(shape, dtype=np.int64)

    def choose(self, obs, epsilon, rng):
        """Training only. Explore uniformly or break ties among the best legal moves."""
        if not 0 <= epsilon <= 1:
            raise ValueError("Exploration probability must be between zero and one.")
        choices = allowed(obs)
        if rng.random() >= epsilon:
            row = self.q[state(obs)]
            best = max(row[a] for a in choices)
            choices = [a for a in choices if row[a] == best]
        return choices[int(rng.integers(len(choices)))]

    def greedy(self, obs):
        """Evaluation only. No exploration or updates. Abstain in unseen states."""
        s = state(obs)
        tried = [a for a in allowed(obs) if self.visits[s][a] > 0]
        return max(tried, key=lambda a: self.q[s][a], default=Action.REVIEW)

    def update(self, obs, action, reward, next_obs, terminated):
        """Learn from one transition. Only the chosen cell changes."""
        if action not in allowed(obs):
            raise ValueError("Cannot train on a blocked action.")
        cell = (*state(obs), action)
        old = float(self.q[cell])

        # At a true terminal state there is no future reward. For a retry,
        # bootstrap from the best *legal* next action, even during exploration.
        next_best = 0.0
        if not terminated:
            row = self.q[state(next_obs)]
            next_best = float(max(row[a] for a in allowed(next_obs)))

        target = reward + self.gamma * next_best
        error = target - old
        self.visits[cell] += 1
        # A per-cell rate keeps common states stable without freezing rare ones.
        rate = min(self.alpha, 10.0 / int(self.visits[cell]))
        new = old + rate * error
        self.q[cell] = new
        return Update(old, reward, next_best, target, error, rate, new)
