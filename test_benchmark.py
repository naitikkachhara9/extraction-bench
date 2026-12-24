import json
from decimal import Decimal
from pathlib import Path

import pytest

from benchmark import classify, summarize


def trial(attempts):
    return {
        "system": "A",
        "document": "doc",
        "expected": {"name": "a"},
        "attempts": attempts,
    }


def test_regression():
    r = summarize(json.loads(Path(__file__).with_name("results.json").read_text()))
    assert [(s["matching"], s["expected"]) for s in r] == [(101, 210), (210, 210)]
    assert all(s["cost_usd"] is None for s in r)


def test_cost_includes_retries():
    common = {
        "input_tokens": 100,
        "cached_tokens": 25,
        "cost_usd": 0.05,
        "latency_ms": 15,
    }
    result = summarize(
        [trial([{**common, "error": "busy"}, {**common, "fields": {"name": "a"}}])]
    )[0]
    assert result["cost_per_success_usd"] == Decimal("0.10")
    assert result["recovered"] == 1 and result["cache_share"] == Decimal("0.25")
    assert result["p95_ms"] == 30


def test_no_success():
    result = summarize([trial([{"fields": {}, "cost_usd": 0}])])[0]
    assert result["missing"] == 1 and result["cost_per_success_usd"] is None


def test_invalid_output_and_extra():
    assert classify({"x": 1}, {"fields": [1]})[0] == "invalid output"
    assert classify({"x": 1}, {"fields": {"x": 1, "invented": 2}})[0] == "schema error"
    assert classify({"x": 1}, {"fields": {"x": True}})[0] == "schema error"


@pytest.mark.parametrize(
    "change", [{"expected": {"name": "b"}}, {"document": "different"}, {"system": "A"}]
)
def test_unpaired(change):
    row = trial([{"fields": {"name": "a"}}])
    with pytest.raises(ValueError):
        summarize([row, {**row, "system": "B", **change}])


def test_incomplete_metadata_does_not_hide_errors():
    with pytest.raises(ValueError):
        summarize([trial([{"cost_usd": -1}, {}])])
    with pytest.raises(ValueError):
        summarize(
            [
                trial(
                    [
                        {"input_tokens": 1, "cached_tokens": 2},
                        {"input_tokens": 3, "cached_tokens": 1},
                    ]
                )
            ]
        )


def test_type_errors_do_not_count_as_valid():
    result = summarize([trial([{"fields": {"name": False}}])])[0]
    assert result["schema_valid"] == 0


def test_percentiles_and_missing_timing():
    rows = [
        {**trial([{"fields": {"name": "a"}, "latency_ms": i}]), "document": str(i)}
        for i in range(1, 21)
    ]
    result = summarize(rows)[0]
    assert (result["p50_ms"], result["p95_ms"]) == (10, 19)
    del rows[0]["attempts"][0]["latency_ms"]
    assert summarize(rows)[0]["p95_ms"] is None
