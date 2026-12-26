"""Let the learner act as the policy and replay a deterministic episode."""

import streamlit as st

from routing import MAX_CALLS, Action, ExtractionEnv, allowed
from simulate import POLICIES, compare, rules, run_episode
from synthetic import CALLS, TYPES

st.set_page_config(page_title="Routing lab · Extraction Bench", layout="wide")

NAMES = {
    Action.ACCEPT: "Accept",
    Action.TARGETED_RETRY: "Targeted retry",
    Action.CHANGE_PROMPT: "Change prompt",
    Action.UPGRADE: "Use stronger model",
    Action.REVIEW: "Send to review",
}
RESULTS = {
    "correct": "Correct acceptance",
    "incorrect": "Incorrect acceptance",
    "review": "Sent to review",
}


def restart():
    st.session_state.lab_actions = []


def advance():
    st.session_state.lab_seed += 1
    restart()


def choose(action):
    st.session_state.lab_actions.append(action)


if "lab_actions" not in st.session_state or "lab_seed" not in st.session_state:
    restart()

with st.sidebar:
    st.subheader("Choose a document")
    seed = st.number_input(
        "Document seed", min_value=0, value=5, step=1, key="lab_seed", on_change=restart
    )
    reset_col, next_col = st.columns(2)
    reset_col.button("Replay", on_click=restart, width="stretch")
    next_col.button("Next", on_click=advance, width="stretch")
    st.caption(
        "The same seed recreates the same statement. Replay to test another decision."
    )
    st.markdown("**Guided examples**")
    st.markdown(
        "**5** · Can a cheap retry help?\n\n**3** · When should you stop retrying?\n\n**7** · Can balanced figures be wrong?"
    )
    st.divider()
    st.caption(
        "Synthetic data only. Prices, delays and error rates are assumptions. This exercise uses fixed rules."
    )
    st.page_link("pages/2_Q_learning.py", label="Next · Train a Q-learning agent")

env = ExtractionEnv()
obs, info = env.reset(seed=seed)
history = []
done = False
for action in st.session_state.lab_actions:
    obs, reward, done, _, info = env.step(action)
    parts = info["reward_parts"]
    history.append(
        {
            "Action": NAMES[action],
            "Outcome": parts["outcome"],
            "Extra call": parts["request"],
            "Cost penalty": round(parts["cost"], 4),
            "Time penalty": round(parts["time"], 4),
            "Reward": round(reward, 4),
        }
    )

score = sum(row["Reward"] for row in history)
st.caption(f"EXTRACTION BENCH   /   ROUTING LAB   /   DOCUMENT {seed}")
st.title("Would you trust this extraction?")
st.write(
    "You choose the next action. Aim for a correct statement with as few extra calls as possible."
)
calls, cost, time, result = st.columns(4)
calls.metric("Model calls", f"{MAX_CALLS - obs['remaining']} of {MAX_CALLS}")
cost.metric("Simulated cost", f"${obs['cost_mills'] / 1000:.3f}")
time.metric("Model time", f"{obs['latency_ms'] / 1000:.3f} s")
result.metric("Return so far", f"{score:+.4f}" if history else "—")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Observed statement")
    quality = "Blurry scan" if obs["blurry"] else "Clear scan"
    layout = "Unusual layout" if obs["unusual_layout"] else "Standard layout"
    strategy = CALLS[obs["last_read"] or None][0]
    st.caption(f"{quality} · {layout} · {strategy.capitalize()}")
    expected = env.record(str(seed), "You")["expected"] if done else None
    table = []
    for key, kind in TYPES.items():
        value = info["fields"].get(key)
        display = "Missing" if value is None else str(value)
        if value is not None and type(value) is not kind:
            display += " (wrong type)"
        row = {"Field": key.capitalize(), "Extracted": display}
        if done:
            row["Reference"] = str(expected[key])
        table.append(row)
    st.dataframe(table, hide_index=True, width="stretch")
    if obs["missing"]:
        st.warning("A required field is missing. Acceptance is blocked.")
    elif not obs["schema_valid"]:
        st.warning("A required field has the wrong type. Acceptance is blocked.")
    elif obs["unbalanced"]:
        st.warning("Revenue minus expenses differs from profit. Acceptance is blocked.")
    else:
        st.info(
            "All fields are present and the amounts balance. The quarter can still be wrong."
        )

with right:
    if not done:
        st.subheader("Choose an action")
        st.caption(f"Decision {len(history) + 1} · Remaining calls: {obs['remaining']}")
        for action in Action:
            label = NAMES[action]
            if action in CALLS:
                label += f"  ·  ${CALLS[action][1] / 1000:.3f}"
            st.button(
                label,
                on_click=choose,
                args=(action,),
                key=action.name,
                disabled=action not in allowed(obs),
                width="stretch",
            )
        with st.expander("What would the fixed rules choose?"):
            st.write(NAMES[rules(obs)])
            st.caption(
                "This policy uses the same visible checks as you. It has no access to the reference."
            )
    else:
        outcome = info["outcome"]
        st.subheader(RESULTS[outcome])
        if outcome == "incorrect":
            st.error(
                "The quarter was wrong. Balanced arithmetic could not detect that error."
            )
        elif outcome == "review":
            st.info(
                "You handed this off for review. We score the handoff without assuming a reviewer fixed anything."
            )
        else:
            st.success("All four fields match the hidden reference.")
        comparison = [
            {"Policy": "You", "Outcome": RESULTS[outcome], "Return": f"{score:+.4f}"}
        ]
        for name, policy in POLICIES.items():
            run = run_episode(ExtractionEnv(), seed, name, policy)
            comparison.append(
                {
                    "Policy": name,
                    "Outcome": RESULTS[run["outcome"]],
                    "Return": f"{run['return']:+.4f}",
                }
            )
        st.dataframe(comparison, hide_index=True, width="stretch")
        st.button("Try another route", on_click=restart, type="primary")

st.subheader("How the score works")
st.write(
    "Each action earns a **reward**. Their sum is your **return** for this document."
)
if history:
    st.dataframe(history, hide_index=True, width="stretch")
st.caption(
    "Correct acceptance +10 · Incorrect acceptance −30 · Review −5 · Extra call −1 · Each cent −0.5 · Each second −0.1"
)
st.caption(
    "The first decision includes the cost and time of the initial read. Review time and labor are excluded."
)
with st.expander("Inspect the observation and allowed actions"):
    st.json(obs)
    st.write(
        [NAMES[a] for a in Action if info["action_mask"][a]]
        if not done
        else "Episode finished."
    )

st.divider()
if st.toggle("Compare the two fixed policies on 1,000 documents"):
    st.caption(
        f"Both policies get the same synthetic first reads, starting at seed {seed}."
    )
    _, reports = compare(seed, 1000)
    st.dataframe(
        [
            {
                "Policy": r["policy"],
                "Correct accepts": r["correct"],
                "Wrong accepts": r["incorrect"],
                "Reviews": r["review"],
                "Error among accepts": f"{r['error_among_accepted']:.2%}"
                if r["error_among_accepted"] is not None
                else "—",
                "Total cost": f"${r['total_usd']:.3f}",
                "Mean return": f"{r['mean_return']:.3f}",
            }
            for r in reports
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "One pass sends failed checks straight to review. Retry rules may spend more to recover a document. Compare the number of mistakes as well as the rate among accepted documents."
    )
