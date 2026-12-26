import json
from pathlib import Path

import streamlit as st

from benchmark import classify, summarize

st.set_page_config(page_title="Extraction benchmark", layout="wide")
st.title("Extraction benchmark")
st.caption("Paired evaluation · final attempt per document · no API calls")
st.page_link(
    "pages/1_Routing_lab.py",
    label="Try the routing lab with a synthetic statement",
    icon=":material/experiment:",
)
st.page_link(
    "pages/2_Q_learning.py",
    label="Train a Q-learning agent and inspect its decisions",
    icon=":material/school:",
)
st.page_link(
    "pages/3_Real_filings.py",
    label="Compare routing decisions on six real quarterly filings",
    icon=":material/description:",
)
upload = st.file_uploader(
    "Compare a local run or inspect the included quarterly results", type=["json"]
)
try:
    rows = json.loads(
        upload.getvalue()
        if upload
        else Path(__file__).with_name("results.json").read_bytes()
    )
    runs = summarize(rows)
except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
    st.error(
        "Check the input schema. Use the same documents and labels for every system."
    )
    st.stop()
for col, r in zip(st.columns(len(runs)), runs, strict=True):
    col.metric(str(r["system"]), f"{r['accuracy']:.1%}")
    col.caption(
        f"{r['matching']} of {r['expected']} fields · {r['perfect_documents']} exact documents"
    )
with st.expander("Diagnostics and costs"):
    st.caption(
        "Missing timing, billing or token records produce nulls. Null does not imply zero."
    )
    st.json(json.loads(json.dumps(runs, default=str)))
doc = st.selectbox("Document", sorted({r["document"] for r in rows}))
errors = st.toggle("Differences only", value=True)
comparisons = {}
for record in rows:
    if record["document"] != doc:
        continue
    attempt = record["attempts"][-1]
    _, states = classify(record["expected"], attempt)
    for k, v in record["expected"].items():
        row = comparisons.setdefault(k, {"Field": k, "Expected": str(v), "diff": False})
        row[record["system"]] = (
            str((attempt.get("fields") or {}).get(k))
            if states[k] != "missing"
            else "Missing"
        )
        row["diff"] |= states[k] != "match"
st.dataframe(
    [
        {k: v for k, v in row.items() if k != "diff"}
        for row in comparisons.values()
        if not errors or row["diff"]
    ],
    width="stretch",
)
