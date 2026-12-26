"""Toy statements and model responses. All probabilities and prices are assumptions."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class Action(IntEnum):
    ACCEPT = 0
    TARGETED_RETRY = 1
    CHANGE_PROMPT = 2
    UPGRADE = 3
    REVIEW = 4


# Fixed charge in thousandths of a dollar and simulated base latency in ms.
# None denotes the compulsory first read, before the policy makes a decision.
CALLS = {
    None: ("first read", 8, 1500),
    Action.TARGETED_RETRY: ("targeted retry", 3, 600),
    Action.CHANGE_PROMPT: ("alternate prompt", 9, 1600),
    Action.UPGRADE: ("strong model", 25, 2800),
}

TYPES = {"quarter": str, "revenue": int, "expenses": int, "profit": int}


def validate(fields):
    """Only public schema and arithmetic. No label or simulator flags needed."""
    missing = sum(key not in fields for key in TYPES)
    valid = fields.keys() == TYPES.keys() and all(
        type(fields[key]) is kind for key, kind in TYPES.items()
    )
    mismatch = valid and fields["revenue"] - fields["expenses"] != fields["profit"]
    return {"missing": missing, "schema_valid": int(valid), "unbalanced": int(mismatch)}


@dataclass(frozen=True)
class Statement:
    expected: dict
    blurry: bool
    unusual_layout: bool
    unsupported: bool

    @classmethod
    def sample(cls, rng: np.random.Generator):
        revenue = int(rng.integers(300, 5000))
        expenses = int(rng.integers(100, revenue))
        layout = bool(rng.random() < 0.3)
        return cls(
            expected={
                "quarter": f"Q{rng.integers(1, 5)}",
                "revenue": revenue,
                "expenses": expenses,
                "profit": revenue - expenses,
            },
            blurry=bool(rng.random() < 0.25),
            unusual_layout=layout,
            unsupported=layout and bool(rng.random() < 0.25),
        )

    def _read_page(self, rng, action):
        # A missing line item in the parser survives even a stronger model.
        fields = self.expected.copy()
        if self.unsupported:
            fields["expenses"] -= 40
            return fields

        error_rate = 0.14 + 0.32 * self.blurry + 0.30 * self.unusual_layout
        if action == Action.CHANGE_PROMPT:
            error_rate *= 0.45 if self.unusual_layout else 0.90
        elif action == Action.UPGRADE:
            error_rate *= 0.22

        if rng.random() < error_rate:
            error = rng.random()
            if error < 0.40:
                del fields["expenses"]
            elif error < 0.55:
                fields["revenue"] = str(fields["revenue"])
            elif error < 0.85:
                fields["profit"] += 10
            else:
                # A plausible wrong quarter passes every arithmetic check.
                fields["quarter"] = f"Q{int(fields['quarter'][1]) % 4 + 1}"
        return fields

    def read(self, rng, action=None, previous=None):
        name, mills, base_ms = CALLS[action]
        if action == Action.TARGETED_RETRY:
            fields = previous.copy()
            # Re-read only the missing, malformed or inconsistent numbers.
            targets = [k for k, t in TYPES.items() if type(fields.get(k)) is not t]
            if not targets:
                targets = ["revenue", "expenses", "profit"]
            chance = 0.9 if len(targets) == 1 else 0.55
            if not self.unsupported and rng.random() < chance - 0.35 * self.blurry:
                fields.update({k: self.expected[k] for k in targets})
        else:
            fields = self._read_page(rng, action)

        return {
            "strategy": name,
            "fields": fields,
            "cost_usd": mills / 1000,
            "latency_ms": base_ms + int(rng.integers(0, 401)),
        }
