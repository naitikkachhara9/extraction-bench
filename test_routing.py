"""Exercise the environment contract, hidden failures and paired benchmark export."""

import json

import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env
from streamlit.testing.v1 import AppTest

from benchmark import classify, summarize
from routing import MAX_CALLS, Action, ExtractionEnv, Rewards, allowed
from simulate import compare, rules, run_episode


def test_gymnasium_contract_and_seed_replay():
    env = ExtractionEnv()
    check_env(env, skip_render_check=True)
    before = run_episode(env, 5, "rules", rules)
    run_episode(env, 3, "rules", rules)
    assert run_episode(env, 5, "rules", rules) == before


def test_labels_are_hidden_and_diagnostics_cannot_modify_the_environment():
    env = ExtractionEnv()
    with pytest.raises(ResetNeeded):
        env.step(Action.REVIEW)
    obs, info = env.reset(seed=5)
    assert set(info) == {"action_mask", "fields", "outcome"}
    assert info["outcome"] is None
    assert {"expected", "unsupported", "correct", "seed"}.isdisjoint(obs)
    with pytest.raises(ResetNeeded):
        env.record("d", "p")
    with pytest.raises(ValueError):
        env.step(100)
    info["fields"]["expenses"] = 2798
    info["action_mask"][Action.ACCEPT] = 1
    obs["schema_valid"] = 1
    _, _, done, _, info = env.step(Action.ACCEPT)
    assert done and info["blocked"] and info["outcome"] == "review"
    assert "expenses" not in info["fields"]
    assert not info["action_mask"].any()
    with pytest.raises(ResetNeeded):
        env.step(Action.ACCEPT)


def test_balanced_statement_can_be_wrong():
    env = ExtractionEnv()
    obs, info = env.reset(seed=7)
    assert Action.ACCEPT in allowed(obs)
    assert info["fields"]["quarter"] == "Q4"
    _, reward, done, _, info = env.step(Action.ACCEPT)
    assert done and info["outcome"] == "incorrect" and reward < -30
    assert env.record("d", "p")["expected"]["quarter"] == "Q3"


def test_missing_field_repaired_and_costs_charged_once():
    env = ExtractionEnv()
    obs, info = env.reset(seed=5)
    assert obs["missing"] == 1 and not info["action_mask"][Action.ACCEPT]
    before = info["fields"]
    obs, reward, done, _, info = env.step(Action.TARGETED_RETRY)
    assert not done and not obs["missing"] and info["action_mask"][Action.ACCEPT]
    assert before.items() <= info["fields"].items()
    assert obs["cost_mills"] == 11 and obs["latency_ms"] == 2358
    assert reward == pytest.approx(-1 - 0.55 - 0.2358)
    _, final, done, _, info = env.step(Action.ACCEPT)
    assert done and final == 10 and info["outcome"] == "correct"
    summary = summarize([env.record("d", "p")])[0]
    assert summary["recovered"] == 1 and summary["attempts"] == 2
    assert float(summary["cost_usd"]) == 0.011


@pytest.mark.parametrize(
    "invalid", [Action.ACCEPT, Action.UPGRADE, Action.TARGETED_RETRY]
)
def test_structural_failure_cannot_bypass_validation_or_exceed_budget(invalid):
    env = ExtractionEnv()
    env.reset(seed=3)
    for action in [Action.CHANGE_PROMPT, Action.UPGRADE]:
        obs, _, done, truncated, info = env.step(action)
        assert obs["unbalanced"] and not (done or truncated or info["blocked"])
    assert allowed(obs) == (Action.REVIEW,)
    _, reward, done, _, info = env.step(invalid)
    assert done and info["blocked"] and info["outcome"] == "review"
    assert reward == -5
    assert len(env.record("d", "p")["attempts"]) == MAX_CALLS


def test_reward_weights_are_independent_of_safety_checks():
    env = ExtractionEnv(Rewards(correct=100, review=-2, per_cent=0, per_second=0))
    env.reset(seed=5)
    _, reward, _, _, info = env.step(Action.ACCEPT)
    assert info["outcome"] == "review" and reward == -2


def test_random_legal_paths_terminate_and_bill_every_attempt():
    env = ExtractionEnv()
    env.action_space.seed(8)
    for seed in range(200):
        obs, info = env.reset(seed=seed)
        score = 0
        for _ in range(MAX_CALLS):
            action = env.action_space.sample(mask=info["action_mask"])
            assert action in allowed(obs)
            obs, reward, done, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert not truncated and not info["blocked"]
            score += reward
            if done:
                break
        assert done
        row = env.record("d", "p")
        attempts = row["attempts"]
        outcome = row["outcome"]
        if outcome != "review":
            status, _ = classify(row["expected"], attempts[-1])
            assert (outcome == "correct") == (status == "success")
        expected = {"correct": 10, "incorrect": -30, "review": -5}[outcome]
        expected -= len(attempts) - 1
        expected -= sum(a["cost_usd"] * 50 + a["latency_ms"] / 10000 for a in attempts)
        assert score == pytest.approx(expected)


def test_paired_policies_and_json_round_trip():
    rows, reports = compare(5, 100)
    assert len(rows) == 200 and len(reports) == 2
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        assert left["expected"] == right["expected"]
        assert left["attempts"][0] == right["attempts"][0]
        assert all(not step["blocked"] for step in right["steps"])
    totals = summarize(json.loads(json.dumps(rows)))
    for report, stats in zip(reports, totals, strict=True):
        assert stats["system"] == report["policy"]
        assert stats["attempts"] == report["calls"]
        assert report["correct"] + report["incorrect"] + report["review"] == 100
    _, single = compare(5, 1)
    assert single[0]["error_among_accepted"] is None
    assert single[1]["error_among_accepted"] == 0
    with pytest.raises(ValueError):
        compare(1, 0)


def test_lab_walkthrough_and_replay():
    app = AppTest.from_file("app.py", default_timeout=15).run()
    assert not app.exception and len(app.metric) == 2
    app.switch_page("pages/1_Routing_lab.py").run()
    assert app.button(key="ACCEPT").disabled
    assert "Reference" not in app.dataframe[0].value
    app.button(key="TARGETED_RETRY").click().run()
    app.button(key="ACCEPT").click().run()
    assert not app.exception and app.success
    assert "Reference" in app.dataframe[0].value
    assert app.metric[-1].value == "+8.2142"
    app.toggle[0].set_value(True).run()
    assert len(app.dataframe[-1].value) == 2
    app.toggle[0].set_value(False).run()
    app.number_input[0].set_value(7).run()
    app.button(key="ACCEPT").click().run()
    assert not app.exception and app.error and app.metric[-1].value == "-30.5811"
    next(b for b in app.button if b.label == "Replay").click().run()
    assert not app.exception and "Reference" not in app.dataframe[0].value
