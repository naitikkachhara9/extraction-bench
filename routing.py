"""One Gymnasium episode routes one synthetic extraction to acceptance or review."""

from copy import deepcopy
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from benchmark import classify, total
from synthetic import CALLS, TYPES, Action, Statement, validate

MAX_CALLS = 3


def allowed(obs):
    """Both policy and environment use the same hard validation and call limits."""
    clean = obs["schema_valid"] and not obs["unbalanced"]
    actions = [Action.REVIEW]
    if clean:
        actions.append(Action.ACCEPT)
    if obs["remaining"]:
        if not clean:
            actions.append(Action.TARGETED_RETRY)
        actions.extend([Action.CHANGE_PROMPT, Action.UPGRADE])
    return tuple(actions)


@dataclass(frozen=True)
class Rewards:
    correct: float = 10
    incorrect: float = -30
    review: float = -5
    extra_request: float = -1
    per_cent: float = -0.5
    per_second: float = -0.1

    def parts(self, outcome, requests, retry):
        # Include the first read exactly once, on the first decision. Gym's
        # reset() returns no reward. Each later step pays only for new work.
        return {
            "outcome": {
                "correct": self.correct,
                "incorrect": self.incorrect,
                "review": self.review,
                None: 0,
            }[outcome],
            "request": self.extra_request if retry else 0,
            "cost": self.per_cent * float(total(requests, "cost_usd")) * 100,
            "time": self.per_second * float(total(requests, "latency_ms")) / 1000,
        }


class ExtractionEnv(gym.Env):
    """Partially observable routing task. Hidden labels are used only for scoring."""

    def __init__(self, rewards=Rewards()):
        self.rewards = rewards
        self.action_space = spaces.Discrete(len(Action))
        max_mills = max(call[1] for call in CALLS.values()) * MAX_CALLS
        max_ms = (max(call[2] for call in CALLS.values()) + 400) * MAX_CALLS
        self.observation_space = spaces.Dict(
            {
                "blurry": spaces.Discrete(2),
                "unusual_layout": spaces.Discrete(2),
                "missing": spaces.Discrete(len(TYPES) + 1),
                "schema_valid": spaces.Discrete(2),
                "unbalanced": spaces.Discrete(2),
                "remaining": spaces.Discrete(MAX_CALLS),
                "last_read": spaces.Discrete(len(CALLS)),
                "cost_mills": spaces.Discrete(max_mills + 1),
                "latency_ms": spaces.Discrete(max_ms + 1),
            }
        )
        self._done = True
        self._outcome = None

    def _observe(self):
        return {
            "blurry": int(self._statement.blurry),
            "unusual_layout": int(self._statement.unusual_layout),
            **validate(self._attempts[-1]["fields"]),
            "remaining": MAX_CALLS - len(self._attempts),
            "last_read": self._last_read,
            "cost_mills": int(total(self._attempts, "cost_usd") * 1000),
            "latency_ms": int(total(self._attempts, "latency_ms")),
        }

    def _info(self, obs):
        actions = () if self._done else allowed(obs)
        return {
            "action_mask": np.array([a in actions for a in Action], dtype=np.int8),
            "fields": self._attempts[-1]["fields"].copy(),
            "outcome": self._outcome,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._statement = Statement.sample(self.np_random)
        self._attempts = [self._statement.read(self.np_random)]
        self._last_read = 0
        self._outcome = None
        self._done = False
        obs = self._observe()
        return obs, self._info(obs)

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Call reset() to start a new document.")
        if not self.action_space.contains(action):
            raise ValueError(f"Unknown action {action!r}")
        action = Action(int(action))
        # Even an agent ignoring the mask cannot bypass a failed check, loop
        # indefinitely or incur an extra charge after exhausting the budget.
        blocked = action not in allowed(self._observe())
        if blocked:
            action = Action.REVIEW

        bill_from = 0 if len(self._attempts) == 1 else len(self._attempts)
        if action == Action.ACCEPT:
            result, _ = classify(self._statement.expected, self._attempts[-1])
            self._outcome = "correct" if result == "success" else "incorrect"
        elif action == Action.REVIEW:
            self._outcome = "review"
        else:
            self._attempts.append(
                self._statement.read(
                    self.np_random, action, self._attempts[-1]["fields"]
                )
            )
            self._last_read = int(action)

        self._done = self._outcome is not None
        parts = self.rewards.parts(
            self._outcome, self._attempts[bill_from:], retry=not self._done
        )
        obs = self._observe()
        info = {**self._info(obs), "reward_parts": parts, "blocked": blocked}
        # At the call limit, the final accept/review decision is still available.
        return obs, sum(parts.values()), self._done, False, info

    def record(self, document, system):
        """Export only completed episodes, in Extraction Bench's paired format."""
        if self._outcome is None:
            raise gym.error.ResetNeeded("Finish the episode before scoring its labels.")
        return {
            "document": document,
            "system": system,
            "expected": self._statement.expected.copy(),
            "attempts": deepcopy(self._attempts),
            "outcome": self._outcome,
        }
