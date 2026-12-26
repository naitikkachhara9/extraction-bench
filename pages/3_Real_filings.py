"""Interactive offline review of a fixed six-filing transfer study."""

import json

import streamlit as st

from filings import STUDY, grade, outcome, summarize_study

st.set_page_config(page_title="Real filings · Extraction Bench", layout="wide")
study = json.loads(STUDY.read_text(encoding="utf-8"))
cases = study["cases"]
labels = {
    "REVIEW": "Review",
    "ACCEPT": "Accept",
    "UPGRADE": "Upgrade",
    "TARGETED_RETRY": "Targeted retry",
    "CHANGE_PROMPT": "Change prompt",
}
status = {
    "correct": "Accepted · exact",
    "incorrect": "Accepted · wrong",
    "review": "Review",
    "unobserved": "Incomplete",
}

st.caption("EXTRACTION BENCH   /   REAL FILINGS   /   OFFLINE REPLAY")
st.title("Did the agent help?")
st.write(
    "The frozen agent recovered three profit figures for Tata Consumer. All three policies accepted the same three filings. The other statements still need review."
)
st.caption(
    "Six consolidated statements · Three quarters each · Twelve values per quarter"
)
batch = st.segmented_control(
    "Sample", ["All six", "Development", "Follow-up"], default="All six"
)
sample = [c for c in cases if not batch or batch == "All six" or c["batch"] == batch]
reports = summarize_study(sample)

st.subheader("After at most one retry")
st.dataframe(
    [
        {
            "Policy": r["policy"],
            "Matches": f"{r['after_one_retry']} / {r['total']}",
            "Agreement": f"{r['after_one_retry'] / r['total']:.2%}",
            "Reads": r["reads"],
        }
        for r in reports
    ],
    width="stretch",
    hide_index=True,
)
st.caption(
    "All first retries returned data. The one-pass policy keeps its original read. Scores include documents that fail reconciliation."
)

st.subheader("Final decisions")
st.dataframe(
    [
        {
            "Policy": r["policy"],
            "Exact accepts": r["correct"],
            "Wrong accepts": r["incorrect"],
            "Review": r["review"],
            "Incomplete": r["unobserved"],
        }
        for r in reports
    ],
    width="stretch",
    hide_index=True,
)
if any(r["unobserved"] for r in reports):
    st.warning(
        "The stronger model returned service errors or timed out. These paths have no final answer and stay blocked. Shared requests can affect multiple policies."
    )
else:
    st.info(
        "These three filings informed Result Beautifier's development. Treat them as regression checks."
    )

st.divider()
st.subheader("Follow a filing")
names = {c["company"]: c for c in sample}
name = st.selectbox(
    "Company",
    list(names),
    index=list(names).index("Tata Consumer Products")
    if "Tata Consumer Products" in names
    else 0,
)
case = names[name]
st.markdown(
    f"[Published filing · page {case['page']}]({case['url']}#page={case['page']}) · Printed in INR {case['unit']} · Compared in ₹ crore"
)
st.dataframe(
    [
        {
            "Policy": policy,
            "Actions": " → ".join(labels[step["action"]] for step in route),
            "Result": status[outcome(case, route)],
        }
        for policy, route in case["routes"].items()
    ],
    hide_index=True,
    width="stretch",
)
policy = st.radio(
    "Inspect a policy", ["Q-learning", "Retry rules", "One pass"], horizontal=True
)
trace = case["routes"][policy]
first = case["reads"]["initial"]
last = case["reads"][trace[-1]["read"]]
ref = case["expected"]
st.markdown("**Observed reads and decisions**")
for i, step in enumerate(trace):
    read = case["reads"][step["read"]]
    result = grade(ref, read)
    check = "Reconciled" if not read["issues"] else "Blocked"
    with st.container(border=True):
        st.write(
            f"**Read {i + 1}** · {result['matches']} of {len(ref)} matched · {check}"
        )
        st.write(f"Next action · **{labels[step['action']]}**")
        if read["issues"]:
            st.caption(read["issues"][0])
        if i:
            st.caption(
                f"{read['model']} · {read['tokens']:,} tokens · {read['latency_ms'] / 1000:.3f} s"
            )
        if "q" in step:
            with st.expander("Why this action?"):
                st.dataframe(
                    [
                        {
                            "Allowed action": labels[a],
                            "Estimated return": v,
                            "Chosen": a == step["action"],
                        }
                        for a, v in step["q"].items()
                    ],
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "These estimates came from synthetic training. The agent sees validation flags and the remaining budget. The reference amounts are hidden."
                )
                st.json(step["observation"])
        if read["issues"]:
            with st.expander("All validation issues"):
                for issue in read["issues"]:
                    st.write(issue)
if outcome(case, trace) == "unobserved":
    failed = case["unavailable"][last["id"] + "/" + trace[-1]["action"]]
    codes = [
        str(f["code"]) for f in study["request_failures"] if f["request"] == failed
    ]
    st.caption(
        f"Upgrade unavailable · HTTP {', '.join(codes)}. Comparison stops at the last returned read."
    )

st.subheader("Check the numbers")
only = st.toggle("Only fields that differed on either read", value=True)
rows = []
for cell, expected in ref.items():
    period, field = cell.split("/")
    before = first["fields"].get(cell)
    after = last["fields"].get(cell)
    if only and before == after == expected:
        continue
    rows.append(
        {
            "Quarter": period,
            "Field": field.replace("_", " ").upper(),
            "Reference": expected,
            "First read": before,
            "Last read": after,
        }
    )
if rows:
    st.dataframe(rows, width="stretch", hide_index=True)
else:
    st.success(
        "Every checked field matched in both reads. Full reconciliation also checks line items outside this sample."
    )
with st.expander("Scope and request log"):
    st.write(
        "Six recorded first reads came from Result Beautifier. Identical retry requests share a response across policies. The four returned retry responses are distinct from four failed requests. The original reads lack comparable timing and billing data."
    )
    st.write(
        "All pages were legible on visual inspection. ITC and Hindustan Unilever put the year-ago quarter before the preceding one. This header order is our proxy for an unusual layout."
    )
    st.caption("Q-table SHA-256 · " + study["snapshot_sha256"])
    st.download_button(
        "Download all six traces",
        STUDY.read_bytes(),
        "filing-study.json",
        "application/json",
    )
