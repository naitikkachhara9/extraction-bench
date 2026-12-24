"""Compare extraction systems on identical labelled documents without live model calls."""

import json
import math
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


def percentile(values, p):
    if not values or any(v is None for v in values):
        return None
    return sorted(values)[math.ceil(len(values) * p) - 1]


def scalar(value):
    if type(value) in (str, bool) or value is None:
        return True
    return type(value) in (int, float) and Decimal(str(value)).is_finite()


def equal(a, b):
    if type(a) is bool or type(b) is bool:
        return a is b
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return (
            math.isfinite(a) and math.isfinite(b) and Decimal(str(a)) == Decimal(str(b))
        )
    return isinstance(a, str) and isinstance(b, str) and a == b or a is b is None


def classify(expected, attempt):
    fields = attempt.get("fields")
    if attempt.get("error"):
        return "request error", dict.fromkeys(expected, "missing")
    if not isinstance(fields, dict):
        return "invalid output", dict.fromkeys(expected, "missing")
    states = {
        k: (
            "missing"
            if k not in fields
            else "match"
            if equal(value, fields[k])
            else "mismatch"
        )
        for k, value in expected.items()
    }
    if fields.keys() != expected.keys() or any(
        not scalar(v)
        or (
            type(v) is not type(expected[k])
            and not (type(v) in (int, float) and type(expected[k]) in (int, float))
        )
        for k, v in fields.items()
    ):
        return "schema error", states
    return ("wrong value" if "mismatch" in states.values() else "success"), states


def total(attempts, key):
    values = [x.get(key) for x in attempts]
    if not all(
        type(v) in (float, int) and math.isfinite(v) and v >= 0
        for v in values
        if v is not None
    ):
        raise ValueError("Invalid usage or time")
    if any(v is None for v in values):
        return None
    return sum(Decimal(str(v)) for v in values)


def summarize(rows):
    labels = {}
    groups = defaultdict(dict)
    for row in rows:
        doc, system, ref = row["document"], row["system"], row["expected"]
        if (
            not ref
            or not isinstance(ref, dict)
            or not row["attempts"]
            or doc in groups[system]
        ):
            raise ValueError("Empty fields, no attempts, or duplicate document")
        if not all(isinstance(x, str) and x.strip() for x in [doc, system]) or not all(
            scalar(v) for v in ref.values()
        ):
            raise ValueError("Use named systems, documents and scalar labels")
        if not isinstance(row["attempts"], list) or not all(
            isinstance(a, dict) for a in row["attempts"]
        ):
            raise ValueError("Expected a list of attempts")
        for attempt in row["attempts"]:
            used = attempt.get("input_tokens")
            cached = attempt.get("cached_tokens")
            for number in (used, cached):
                if number is not None and (type(number) is not int or number < 0):
                    raise ValueError("Token counts must be non-negative integers")
            if used is not None and cached is not None and cached > used:
                raise ValueError("Cached tokens exceed total for an attempt")
        if doc in labels and (
            labels[doc].keys() != ref.keys()
            or any(not equal(labels[doc][k], v) for k, v in ref.items())
        ):
            raise ValueError("Conflicting ground truth")
        labels[doc] = ref
        groups[system][doc] = row["attempts"]
    if not groups or any(set(g) != set(labels) for g in groups.values()):
        raise ValueError("Pair all systems on exactly the same documents")
    outputs = []
    for system, docs in groups.items():
        counts, fields, latency = Counter(), Counter(), []
        all_attempts = []
        for doc, attempts in docs.items():
            all_attempts.extend(attempts)
            latency.append(total(attempts, "latency_ms"))
            first = classify(labels[doc], attempts[0])[0]
            final, outcomes = classify(labels[doc], attempts[-1])
            fields.update(outcomes.values())
            counts[final] += 1
            if len(attempts) > 1:
                counts["retried"] += 1
                if first != "success" and final == "success":
                    counts["recovered"] += 1
        cost = total(all_attempts, "cost_usd")
        tokens = total(all_attempts, "input_tokens")
        cached = total(all_attempts, "cached_tokens")
        if tokens is not None and cached is not None and cached > tokens:
            raise ValueError("Cached tokens exceed total")
        outputs.append(
            {
                "system": system,
                "documents": len(docs),
                "attempts": len(all_attempts),
                "matching": fields["match"],
                "expected": fields.total(),
                "missing": fields["missing"],
                "wrong": fields["mismatch"],
                "accuracy": fields["match"] / fields.total(),
                "schema_valid": counts["success"] + counts["wrong value"],
                "perfect_documents": counts["success"],
                "retried": counts["retried"],
                "recovered": counts["recovered"],
                "p50_ms": percentile(latency, 0.5),
                "p95_ms": percentile(latency, 0.95),
                "cost_usd": cost,
                "cost_per_success_usd": cost / counts["success"]
                if cost is not None and counts["success"]
                else None,
                "cache_share": cached / tokens
                if cached is not None and tokens
                else None,
                "outcomes": {
                    k: counts[k]
                    for k in [
                        "request error",
                        "invalid output",
                        "schema error",
                        "wrong value",
                        "success",
                    ]
                },
            }
        )
    return outputs


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("results.json")
    )
    print(json.dumps(summarize(json.loads(path.read_text())), indent=2, default=str))
