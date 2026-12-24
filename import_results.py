"""Build a paired comparison from local Result Beautifier score files."""

import json
import sys
from pathlib import Path


def convert(directory):
    records = []
    for label, file in [
        ("phase1", directory / "scores.json"),
        ("phase2", directory / "phase2" / "scores.json"),
    ]:
        for run in json.loads(file.read_text())["runs"]:
            if run["mode"] != "Statement page":
                continue
            fields = {}
            for r in run["rows"]:
                key = "/".join([r["group"], r["period"], r["field"]])
                if key in fields:
                    raise ValueError("Duplicate reference cell")
                fields[key] = r
            records.append(
                {
                    "system": label,
                    "document": run["company"],
                    "expected": {k: r["expected"] for k, r in fields.items()},
                    "attempts": [
                        {
                            "fields": {
                                k: r["actual"]
                                for k, r in fields.items()
                                if r["result"] != "missing"
                            }
                        }
                    ],
                }
            )
    return records


if __name__ == "__main__":
    print(json.dumps(convert(Path(sys.argv[1])), ensure_ascii=False, indent=2))
