"""Small, deterministic tests of the maths, environment integration and lesson."""

import json

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from q_learning import Check, QTable, state
from routing import Action, ExtractionEnv, allowed
from train import TEST_SIZE, TEST_START, VALIDATION, Settings, evaluate, snapshot, train


def test_state_shares_experience_without_revealing_answers():
    env = ExtractionEnv()
    good, _ = env.reset(seed=1)
    wrong, _ = env.reset(seed=13)
    assert good["latency_ms"] != wrong["latency_ms"]
    assert state(good) == state(wrong) == (0, 0, Check.PASSED, 2, 0)
    assert state({**good, "cost_mills": 75}) == state(good)
    assert state({**good, "remaining": 0}) != state(good)
    assert state({**good, "last_read": 2}) != state(good)
    assert state({**good, "schema_valid": 0})[2] == Check.WRONG_TYPE


def test_guided_replay_propagates_credit_one_step_at_a_time():
    agent = QTable(alpha=0.2, gamma=1)
    env = ExtractionEnv()
    for retry_q, accept_q in [(-0.35716, 2), (-0.242888, 3.6), (0.1685296, 4.88)]:
        obs, _ = env.reset(seed=5)
        nxt, r, done, _, _ = env.step(Action.TARGETED_RETRY)
        retry = agent.update(obs, Action.TARGETED_RETRY, r, nxt, done)
        assert retry.new == pytest.approx(retry_q)
        final, r, done, _, _ = env.step(Action.ACCEPT)
        accept = agent.update(nxt, Action.ACCEPT, r, final, done)
        assert accept.next_best == 0 and accept.target == 10
        assert accept.new == pytest.approx(accept_q)
        assert agent.q[state(obs)][Action.TARGETED_RETRY] == retry.new
    assert np.count_nonzero(agent.q) == 2 and agent.visits.sum() == 6


def test_target_takes_best_legal_value_even_when_negative():
    env, agent = ExtractionEnv(), QTable(alpha=0.5, gamma=0.8)
    obs, _ = env.reset(seed=3)
    nxt, _, _, _, _ = env.step(Action.CHANGE_PROMPT)
    agent.q[state(nxt)] = [999, -4, -3, -1, -5]  # acceptance is blocked
    u = agent.update(obs, Action.CHANGE_PROMPT, -2, nxt, False)
    assert (u.next_best, u.target, u.new) == pytest.approx((-1, -2.8, -1.4))
    with pytest.raises(ValueError):
        agent.update(obs, Action.ACCEPT, 100, nxt, True)
    assert agent.visits.sum() == 1


def test_zero_discount_and_true_terminal_ignore_future_rewards():
    obs, _ = ExtractionEnv().reset(seed=5)
    for gamma, terminal in [(0, False), (1, True)]:
        agent = QTable(alpha=1, gamma=gamma)
        agent.q[state(obs)] = 99
        action = Action.REVIEW if terminal else Action.UPGRADE
        result = agent.update(obs, action, -5, obs, terminal)
        assert result.target == result.new == -5


def test_visit_schedule_is_local_to_each_action():
    obs, _ = ExtractionEnv().reset(seed=5)
    agent = QTable()
    for _ in range(50):
        assert agent.update(obs, Action.REVIEW, -5, obs, True).rate == 0.2
    assert agent.update(obs, Action.REVIEW, -5, obs, True).rate == 10 / 51
    assert agent.update(obs, Action.UPGRADE, -2, obs, False).rate == 0.2


def test_epsilon_and_policy_masks():
    env, agent = ExtractionEnv(), QTable()
    obs, _ = env.reset(seed=5)
    assert agent.greedy(obs) == Action.REVIEW
    rng = np.random.default_rng(9)
    agent.q[state(obs)][Action.ACCEPT] = 100
    agent.q[state(obs)][Action.UPGRADE] = 9
    assert agent.choose(obs, 0, rng) == Action.UPGRADE
    assert {agent.choose(obs, 1, rng) for _ in range(200)} == set(allowed(obs))
    agent.visits[state(obs)][Action.ACCEPT] = 1
    agent.visits[state(obs)][Action.CHANGE_PROMPT] = 2
    agent.q[state(obs)][Action.CHANGE_PROMPT] = -4
    assert agent.greedy(obs) == Action.CHANGE_PROMPT  # untried moves excluded
    cfg = Settings(episodes=100)
    assert cfg.epsilon(0) == cfg.epsilon_start
    assert cfg.epsilon(99) == pytest.approx(cfg.epsilon_end)
    assert Settings(episodes=1).epsilon(0) == cfg.epsilon_start


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon_start": 1.2},
        {"epsilon_end": -0.1},
        {"epsilon_start": 0.01},
        {"seed": -1},
        {"episodes": 0},
        {"gamma": 1.1},
        {"alpha": 0},
    ],
)
def test_bad_training_settings(kwargs):
    with pytest.raises(ValueError):
        train(Settings(**kwargs))


def test_reproducible_training_and_frozen_paired_evaluation():
    cfg = Settings(episodes=500, seed=0)
    assert VALIDATION.stop <= TEST_START and TEST_START + TEST_SIZE <= cfg.train_start
    agent, history = train(cfg)
    other, duplicate = train(cfg)
    assert history == duplicate and history[-1]["episodes"] == 500
    assert cfg.episodes <= agent.visits.sum() <= 3 * cfg.episodes
    rows, reports = evaluate(agent, documents=120)
    np.testing.assert_array_equal(agent.visits, other.visits)
    np.testing.assert_array_equal(agent.q, other.q)
    assert len(rows) == 360 and len(reports) == 3
    for start in range(0, len(rows), 3):
        group = rows[start : start + 3]
        assert all(r["attempts"][0] == group[0]["attempts"][0] for r in group)
        assert not any(s["blocked"] for s in group[-1]["steps"])
    assert reports[-1]["correct"] > 0
    record = json.loads(
        json.dumps(snapshot(agent, cfg, history, reports), allow_nan=False)
    )
    assert len(record["cells"]) == np.count_nonzero(agent.visits)
    for entry in record["cells"]:
        index = (*entry["state"], entry["action"])
        assert entry["q"] == agent.q[index]
        assert entry["visits"] == agent.visits[index]


def test_interactive_lesson():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    app.switch_page("pages/2_Q_learning.py").run()
    assert not app.exception and app.metric[-1].value == "-0.3572"
    app.slider[0].set_value(5).run()
    assert app.metric[-1].value == "0.1685"
    app.slider[2].set_value(0.0).run()
    assert float(app.metric[-1].value) < 0
    app.segmented_control[0].set_value("2 · Train and test").run()
    assert not app.exception and "Q-learning" in app.dataframe[0].value
    assert len(app.get("download_button")) == 1
    app.segmented_control[0].set_value("3 · Inspect decisions").run()
    assert not app.exception and "Accept" not in app.dataframe[0].value["Action"].values
    assert sum(app.dataframe[0].value["Choice"] == "Selected") == 1
