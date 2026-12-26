"""Optional bridge to Result Beautifier. Live calls require an explicit budget."""

import argparse
import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path
from time import monotonic

from result_beautifier.documents import prepare_document
from result_beautifier.financials import StatementError
from result_beautifier.prompts import (
    JSON_INSTRUCTIONS,
    LINE_ITEMS,
    MASTER_PROMPT,
    SCHEMA,
)
from result_beautifier.report import build_report
from result_beautifier.statement import DIVISORS, OPTIONAL, fiscal_quarter, parse_amount

from filings import FIELDS, frozen_table, run_policies, summarize_study
from routing import Action

LITE = "gemini-3.5-flash-lite"
STRONG = "gemini-3.8-flash"

# Additional totals read from the published income rows, in the printed units.
PRINTED_INCOME = {
    "Britannia": [4679.23, 4495.21, 4305.90],
    "Asian-Paints": [9131.34, 8458.76, 9125.94],
    "Maruti-Suzuki": [537691, 543438, 432904],
}
OLD_NAMES = (
    "Revenue",
    "Other Income",
    "total_income",
    "Materials",
    "Purchases",
    "Inventory",
    "Employees",
    "Finance Cost",
    "Depreciation/Amort.",
    "Published expenses",
    "PBT",
    "Net Profit",
)
ALT = """Second reading. Start by identifying the quarterly column order. Distinguish
continuing and discontinued profits, profit before and after equity interests, and
line items already carrying their sign. Use the final consolidated profit before
attribution. Preserve the table even if a line cannot be represented by the schema.
Never adjust any cells to force the arithmetic to work."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def amount(value):
    return f"{value:.2f}" if value == value.quantize(Decimal("0.01")) else str(value)


def reference(root, name, held):
    path = root / ("held-out" if held else "") / "reference.json"
    ref = json.loads(path.read_text(), parse_float=Decimal, parse_int=Decimal)[name]
    if held:
        periods = ["Q2FY26", "Q1FY26", "Q2FY25"]
        keys, divisor = FIELDS, Decimal(1)
    else:
        periods = ref["periods"]
        ref["total_income"] = [Decimal(str(x)) for x in PRINTED_INCOME[name]]
        keys, divisor = OLD_NAMES, DIVISORS[ref["units"]]
    return {
        f"{p}/{field}": amount(ref[key][i] / divisor)
        for field, key in zip(FIELDS, keys, strict=True)
        for i, p in enumerate(periods)
    }


def quarters(raw):
    return [
        (i, col["end_date"])
        for i, col in enumerate(raw["columns"])
        if col["kind"] == "quarter"
    ]


def inspect_read(raw):
    """Map Result Beautifier's actual controls to the five routing features."""
    cols = quarters(raw)
    fields = {}
    missing = set()
    for line in LINE_ITEMS:
        row = raw[line]
        if not row and line in OPTIONAL:
            continue
        for i, end in cols:
            if i >= len(row) or row[i] is None:
                missing.add(line)
                continue
            if line in FIELDS and raw["unit"] in DIVISORS:
                try:
                    fields[f"{fiscal_quarter(end)}/{line}"] = amount(
                        parse_amount(row[i]) / DIVISORS[raw["unit"]]
                    )
                except StatementError:
                    continue
    try:
        if raw["basis"] != "consolidated" or len(cols) != 3:
            raise StatementError(
                "Expected a consolidated statement with three quarters."
            )
        issues = build_report(raw).issues
        valid = True
    except StatementError as e:
        issues = [str(e)]
        valid = False
    return {
        "fields": fields,
        "issues": issues,
        "missing_rows": sorted(missing),
        "checks": {
            "missing": int(bool(missing)),
            "schema_valid": int(valid),
            "unbalanced": int(valid and bool(issues)),
        },
    }


def request_spec(action, current):
    schema = SCHEMA
    instructions = MASTER_PROMPT
    if action == Action.CHANGE_PROMPT:
        instructions = ALT + "\n" + instructions
    if action == Action.TARGETED_RETRY:
        # Only patch affected rows. Preserve column order, units and other values.
        targets = current["missing_rows"] or [
            "revenue",
            "other_income",
            "total_income",
            "expenses",
            "associates",
            "joint_ventures",
            "exceptional",
            "exceptional_effect",
            "pbt",
            "tax",
            "pat",
        ]
        keys = ["basis", "unit", "columns", *targets]
        schema = {
            **SCHEMA,
            "properties": {k: SCHEMA["properties"][k] for k in keys},
            "required": keys,
        }
        instructions += "\nRecheck only these rows: " + ", ".join(targets)
        instructions += ". Use [] if an optional line is entirely absent. Return only requested keys."
    return {
        "model": STRONG if action == Action.UPGRADE else LITE,
        "prompt": instructions.strip() + "\n\n" + JSON_INSTRUCTIONS.strip(),
        "schema": schema,
    }


def ask_gemini(spec, image):
    import httpx
    from google import genai
    from google.genai import errors, types

    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise ValueError("Live retries require GOOGLE_API_KEY.")
    if any(
        os.environ.get(k)
        for k in (
            "GOOGLE_GEMINI_BASE_URL",
            "GOOGLE_VERTEX_BASE_URL",
            "GOOGLE_GENAI_USE_VERTEXAI",
        )
    ):
        raise ValueError("Use the default Gemini API endpoint.")
    options = types.HttpOptions(
        timeout=90000, retry_options=types.HttpRetryOptions(attempts=1)
    )
    with genai.Client(api_key=key, vertexai=False, http_options=options) as client:
        start = monotonic()
        try:
            response = client.models.generate_content(
                model=spec["model"],
                contents=[
                    spec["prompt"],
                    types.Part.from_bytes(data=image, mime_type="image/png"),
                ],
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=8192,
                    response_mime_type="application/json",
                    response_json_schema=spec["schema"],
                ),
            )
            elapsed = round((monotonic() - start) * 1000)
            meta = response.usage_metadata
            raw = json.loads(response.text)
        except (errors.APIError, httpx.HTTPError, ValueError, TypeError) as e:
            return {
                "error": type(e).__name__,
                "code": getattr(e, "code", None),
                "latency_ms": round((monotonic() - start) * 1000),
            }
    return {
        "raw": raw,
        "latency_ms": elapsed,
        "tokens": getattr(meta, "total_token_count", None),
        "input_tokens": getattr(meta, "prompt_token_count", None),
        "output_tokens": getattr(meta, "candidates_token_count", None),
        "model_version": response.model_version,
    }


class Cache:
    def __init__(self, directory, budget):
        self.directory = directory
        self.remaining = budget
        self.unavailable = set()

    def read(self, spec, source, attempt):
        request = json.dumps(
            [spec, digest(source.data), attempt], sort_keys=True
        ).encode()
        key = digest(request)
        path = self.directory / (key + ".json")
        if path.is_file():
            return key, load(path)
        if not self.remaining or key in self.unavailable:
            return key, None
        self.remaining -= 1
        self.directory.mkdir(parents=True, exist_ok=True)
        response = ask_gemini(spec, source.data)
        if "error" in response:
            self.unavailable.add(key)
            print("Unavailable", key[:10], response, flush=True)
            with (self.directory / "failures.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                print(
                    json.dumps({"request": key, "model": spec["model"], **response}),
                    file=stream,
                )
            return key, None
        with path.open("x", encoding="utf-8") as stream:
            json.dump(response, stream, ensure_ascii=False, indent=2)
        return key, response


def collect_case(root, name, title, url, held, cache, agent):
    pdf = (root / ("held-out" if held else "") / "pdfs" / (name + ".pdf")).read_bytes()
    source = prepare_document(pdf, "application/pdf")
    if held:
        run = load(root / "held-out" / "runs" / (name + "-auto.json"))
        if run["model"] != LITE or run["exceptions"]:
            raise ValueError("Unexpected archived extraction")
        first = run["raw"]
    else:
        first = load(root / "phase2" / "raw" / (name + ".json"))
    if (
        not source.consolidated
        or first["_source"]["page"] != source.page
        or first["_source"]["page_count"] != source.page_count
        or first["_source"].get("edited")
    ):
        raise ValueError("Page mismatch or edited transcription")
    # All six scans were visually legible. Use only header order for layout.
    dates = [date for _, date in quarters(first)]
    flags = {"blurry": 0, "unusual_layout": int(dates != sorted(dates, reverse=True))}
    reads = {
        "initial": {
            "id": "initial",
            "model": LITE,
            "latency_ms": None,
            "tokens": None,
            **inspect_read(first),
        }
    }
    payloads = {"initial": first}
    unavailable = {}

    def retry(action, current, attempt):
        spec = request_spec(action, current)
        key, response = cache.read(spec, source, attempt)
        print(
            name,
            action.name,
            key[:10],
            "recorded" if response else "unobserved",
            flush=True,
        )
        read_id = f"{current['id']}/{action.name}"
        if response is None:
            unavailable[read_id] = key
            return None
        previous = payloads[current["id"]]
        raw = response["raw"]
        if action == Action.TARGETED_RETRY:
            if any(raw[k] != previous[k] for k in ("columns", "unit", "basis")):
                raise ValueError("Targeted response changed units, dates or basis.")
            raw = {**previous, **{k: raw[k] for k in spec["schema"]["required"]}}
        raw = {**raw, "_source": first["_source"]}
        payloads[read_id] = raw
        reads[read_id] = {
            "id": read_id,
            "request": key,
            "model": spec["model"],
            **{k: v for k, v in response.items() if k != "raw"},
            **inspect_read(raw),
        }
        return reads[read_id]

    routes = run_policies(reads["initial"], flags, retry, agent)
    # The reference is deliberately opened only after decisions are complete.
    return {
        "id": name,
        "company": title,
        "url": url,
        "page": source.page,
        "pdf_sha256": digest(pdf),
        "image_sha256": digest(source.data),
        "batch": "Follow-up" if held else "Development",
        "unit": first["unit"],
        "dates": dates,
        "flags": flags,
        "reads": reads,
        "unavailable": unavailable,
        "routes": routes,
        "expected": reference(root, name, held),
    }


def collect(root, table, cache):
    agent, checksum = frozen_table(table)
    sources = [
        (k, k.replace("-", " "), v, False)
        for k, v in load(root / "sources.json").items()
    ]
    sources += [
        (r["id"], r["name"], r["url"], True)
        for r in load(root / "held-out" / "sources.json")
    ]
    cases = [collect_case(root, *source, cache, agent) for source in sources]
    log = cache.directory / "failures.jsonl"
    failures = (
        [json.loads(line) for line in log.read_text().splitlines()]
        if log.exists()
        else []
    )
    requests = {
        r["request"] for c in cases for r in c["reads"].values() if "request" in r
    }
    requests.update(key for c in cases for key in c["unavailable"].values())
    return {
        "snapshot_sha256": checksum,
        "cases": cases,
        "request_failures": [f for f in failures if f["request"] in requests],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live-budget", type=int, default=0, choices=range(9))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    report = collect(args.archive, args.table, Cache(args.cache, args.live_budget))
    print(json.dumps(summarize_study(report["cases"]), indent=2))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
