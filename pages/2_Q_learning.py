"""Interactive lesson with a separate, fresh Q-table for the guided replay."""

import json

import streamlit as st

from q_learning import QTable, state
from routing import Action, ExtractionEnv, allowed
from simulate import run_episode
from train import TEST_SIZE, Settings, evaluate, snapshot, train

st.set_page_config(page_title="Q-learning · Extraction Bench", layout="wide")


@st.cache_data(
    max_entries=6, show_spinner="Training and comparing three policies locally…"
)
def experiment(settings):
    agent, history = train(settings)
    _, reports = evaluate(agent)
    return agent, history, reports


def worked_example():
    st.subheader("Can a costly retry be worth it?")
    st.write(
        "Document 5 is missing expenses. Follow the same two actions three times on a fresh table. Watch how the reward for accepting the corrected result reaches the earlier retry."
    )
    step = st.slider("Update number", 1, 6, 1, key="lesson_step")
    with st.expander("Experiment with the learning rate and discount"):
        alpha = st.slider("Learning rate α", 0.05, 1.0, 0.2, 0.05)
        gamma = st.slider("Future reward weight γ", 0.0, 1.0, 1.0, 0.05)
        st.caption(
            "Try γ = 0 at update 5. The retry can then learn only its immediate cost. These controls affect this replay alone."
        )

    # Rebuild the tiny table on each slider change so moving backwards is exact.
    table, env = QTable(alpha=alpha, gamma=gamma), ExtractionEnv()
    cells = {}
    for i in range(step):
        if i % 2 == 0:
            obs, _ = env.reset(seed=5)
            action = Action.TARGETED_RETRY
        else:
            action = Action.ACCEPT
        nxt, reward, done, _, _ = env.step(action)
        u = table.update(obs, action, reward, nxt, done)
        cells[action] = u.new
        obs = nxt

    title = "Accept the corrected statement" if done else "Retry the missing field"
    st.markdown(f"**Pass {(step + 1) // 2} of 3 · {title}**")
    left, middle, right = st.columns(3)
    left.metric("Previous Q", f"{u.old:.4f}")
    middle.metric("Target", f"{u.target:.4f}")
    right.metric("Updated Q", f"{u.new:.4f}")
    if done:
        st.write(
            "Acceptance ends this episode. The target is the final reward of +10. The retry cell keeps its previous value until we visit it again."
        )
    else:
        st.write(
            f"The retry costs {abs(u.reward):.4f} points. The best legal action after it is currently worth {u.next_best:.4f} points."
        )
    st.code(
        f"target = {u.reward:.4f} + {gamma:.2f} × {u.next_best:.4f} = {u.target:.4f}\n"
        f"error  = {u.target:.4f} − ({u.old:.4f}) = {u.error:.4f}\n"
        f"new Q  = {u.old:.4f} + {u.rate:.2f} × ({u.error:.4f}) = {u.new:.4f}",
        language="text",
    )
    st.caption(
        "Q estimates the points an action will earn, including future decisions. Each update moves one estimate a fraction α of the way toward its target."
    )
    st.dataframe(
        [
            {
                "Situation": "Missing expenses",
                "Action": "Targeted retry",
                "Q now": f"{cells[Action.TARGETED_RETRY]:.4f}",
            },
            {
                "Situation": "Balanced after retry",
                "Action": "Accept",
                "Q now": f"{cells.get(Action.ACCEPT, 0):.4f}",
            },
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "This guided example forces both actions to show how learning works. Training uses many different documents and chooses actions independently."
    )


def configure():
    current = st.session_state.get("q_settings", Settings())
    with st.expander("Training controls"), st.form("training"):
        episodes = st.select_slider(
            "Training episodes",
            options=[1000, 5000, 10000, 30000, 50000],
            value=current.episodes,
        )
        seed = st.number_input(
            "Training seed", min_value=0, max_value=9999, value=current.seed
        )
        left, right = st.columns(2)
        alpha = left.slider("Initial learning rate α", 0.05, 1.0, current.alpha, 0.05)
        gamma = right.slider("Discount γ", 0.0, 1.0, current.gamma, 0.05)
        low, high = st.slider(
            "Exploration range ε",
            0.0,
            1.0,
            (current.epsilon_end, current.epsilon_start),
            0.05,
        )
        st.caption(
            "Exploration falls from the higher value to the lower one. During exploration the agent samples a legal action uniformly."
        )
        if st.form_submit_button("Train with these settings", type="primary"):
            st.session_state.q_settings = Settings(
                episodes, seed, alpha, gamma, epsilon_start=high, epsilon_end=low
            )


def results(settings, agent, history, reports):
    st.subheader("How did the agent do?")
    st.caption(
        f"Training seed {settings.seed} · {settings.episodes:,} episodes · α starts at {settings.alpha:g} · γ = {settings.gamma:g} · ε falls from {settings.epsilon_start:.0%} to {settings.epsilon_end:.0%}"
    )
    st.dataframe(
        {
            "Paired test": [
                "Mean return",
                "Correct accepts",
                "Wrong accepts",
                "Sent to review",
                "Error among accepts",
                "Model calls",
                "Simulated spend",
                "P95 model time",
            ],
            **{
                r["policy"]: [
                    f"{r['mean_return']:.3f}",
                    f"{r['correct']:,}",
                    f"{r['incorrect']:,}",
                    f"{r['review']:,}",
                    f"{r['error_among_accepted']:.2%}"
                    if r["error_among_accepted"] is not None
                    else "—",
                    f"{r['calls']:,}",
                    f"${r['total_usd']:.3f}",
                    f"{r['p95_ms'] / 1000:.3f} s",
                ]
                for r in reports
            },
        },
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"All three policies receive the same {TEST_SIZE:,} test documents. Evaluation freezes the Q-table and turns off exploration. Each run reuses this test set."
    )
    baseline, learned = reports[1:]
    errors = learned["incorrect"] - baseline["incorrect"]
    spend = learned["total_usd"] - baseline["total_usd"]
    error_change = (
        "the same number of"
        if errors == 0
        else f"{abs(errors)} {'fewer' if errors < 0 else 'more'}"
    )
    cost_change = (
        "the same amount"
        if abs(spend) < 0.0005
        else f"${abs(spend):.3f} {'less' if spend < 0 else 'more'}"
    )
    st.info(
        f"Compared with the retry rules, Q-learning accepted {error_change} incorrect statements and spent {cost_change} on simulated calls. Each incorrect acceptance costs 30 points."
    )
    st.subheader("Learning over time")
    # A fixed domain keeps trackpad scrolling from zooming into negative episodes.
    st.vega_lite_chart(
        spec={
            "data": {
                "values": [
                    {"Episodes": h["episodes"], "Mean return": h[key], "Policy": label}
                    for h in history
                    for key, label in [
                        ("training_return", "Training"),
                        ("validation_return", "Validation"),
                    ]
                ]
            },
            "mark": {"type": "line", "point": True},
            "encoding": {
                "x": {
                    "field": "Episodes",
                    "type": "quantitative",
                    "axis": {"tickCount": 6, "format": "~s"},
                    "scale": {"domain": [0, settings.episodes], "nice": False},
                },
                "y": {"field": "Mean return", "type": "quantitative"},
                "color": {
                    "field": "Policy",
                    "type": "nominal",
                    "legend": {"orient": "top", "title": None},
                    "scale": {"range": ["#239FB8", "#E49138"]},
                },
                "tooltip": [
                    {"field": "Policy"},
                    {"field": "Episodes", "type": "quantitative"},
                    {"field": "Mean return", "type": "quantitative", "format": ".3f"},
                ],
            },
            "height": 230,
        },
        width="stretch",
    )
    st.caption(
        "Training averages the most recent batch, including exploratory moves. Validation replays the same 256 separate documents without exploration. A rising training curve can partly reflect fewer random moves."
    )
    st.download_button(
        "Download Q-table and metrics",
        json.dumps(snapshot(agent, settings, history, reports), indent=2),
        "q-learning.json",
        "application/json",
    )


def inspect_policy(agent):
    st.subheader("Why this action?")
    seed = st.number_input("Document seed", 0, 99999, 5)
    st.caption(
        "Try 5 for a missing field, 7 for a blurry scan or 13 for a wrong quarter that passes validation."
    )
    record = run_episode(ExtractionEnv(), seed, "Q-learning", agent.greedy)
    steps = record["steps"]
    names = [
        f"{i + 1}. {s['action'].replace('_', ' ').title()}" for i, s in enumerate(steps)
    ]
    step = st.radio("Agent's path", names, horizontal=True)
    obs = steps[names.index(step)]["observation"]
    s = state(obs)
    selected = agent.greedy(obs)
    st.write(
        " · ".join(
            [
                "Blurry scan" if obs["blurry"] else "Clear scan",
                "Unusual layout" if obs["unusual_layout"] else "Standard layout",
                s[2].name.replace("_", " ").title(),
                f"{obs['remaining']} calls left",
            ]
        )
    )
    st.dataframe(
        [
            {
                "Action": a.name.replace("_", " ").title(),
                "Learned Q": f"{agent.q[s][a]:.4f}" if agent.visits[s][a] else "—",
                "Updates": int(agent.visits[s][a]),
                "Choice": "Selected" if a == selected else "",
            }
            for a in allowed(obs)
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "The agent chooses the highest estimated return among legal actions it tried. If none were tried, it sends the document to review."
    )
    outcome = {
        "correct": "Correct acceptance",
        "incorrect": "Wrong acceptance",
        "review": "Sent to review",
    }[record["outcome"]]
    st.write(f"**{outcome}** · Actual episode return {record['return']:+.4f}")
    st.write(
        "An estimate averages over similar situations. Try seeds 1 and 13. They look identical to the agent on the first read, even though only one quarter is correct."
    )
    with st.expander("Compare the final read with the reference"):
        st.json(
            {
                "extracted": record["attempts"][-1]["fields"],
                "reference": record["expected"],
            }
        )


st.caption("EXTRACTION BENCH   /   SYNTHETIC EXPERIMENT")
st.title("Q-learning from scratch")
sections = ["1 · Watch an update", "2 · Train and test", "3 · Inspect decisions"]
section = st.segmented_control(
    "Lesson", sections, default=sections[0], label_visibility="collapsed"
)
if section == sections[0] or section is None:
    worked_example()
else:
    if section == sections[1]:
        configure()
    settings = st.session_state.get("q_settings", Settings())
    agent, history, reports = experiment(settings)
    if section == sections[1]:
        results(settings, agent, history, reports)
    else:
        inspect_policy(agent)
