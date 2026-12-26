"""Replay real, fixed observations without any credentials or model requests."""

import json
from copy import deepcopy

import pytest
from streamlit.testing.v1 import AppTest

from filings import STUDY, frozen_table, grade, outcome, replay, route, summarize_study
from q_learning import QTable
from routing import Action, allowed
from train import Settings, snapshot, train


@pytest.fixture
def cases():
    return json.loads(STUDY.read_text(encoding="utf-8"))["cases"]


def test_shared_reads_and_denominators(cases):
    assert len({c["pdf_sha256"] for c in cases}) == len(cases) == 6
    for c in cases:
        assert len(c["expected"]) == 36
        for trace in c["routes"].values():
            assert trace[0]["read"] == "initial"
            assert all(Action[s["action"]] in allowed(s["observation"]) for s in trace)
            assert not any("reference" in s["observation"] for s in trace)
    single, rules, learned = summarize_study(cases)
    assert (
        single["after_one_retry"],
        rules["after_one_retry"],
        learned["after_one_retry"],
    ) == (210, 210, 213)
    assert (
        learned["correct"],
        learned["incorrect"],
        learned["review"],
        learned["unobserved"],
    ) == (3, 0, 2, 1)
    assert learned["reads"] == rules["reads"] == 9
    assert (rules["unobserved"], rules["review"]) == (2, 1)
    assert all(r["total"] == 216 for r in (single, rules, learned))
    followup = [c for c in cases if c["batch"] == "Follow-up"]
    assert [r["after_one_retry"] for r in summarize_study(followup)] == [102, 102, 105]
    with pytest.raises(ValueError):
        summarize_study([cases[0], cases[0]])


def test_matching_selected_values_does_not_bypass_reconciliation(cases):
    itc = next(c for c in cases if c["id"] == "itc")
    assert grade(itc["expected"], itc["reads"]["initial"])["exact"]
    assert itc["reads"]["initial"]["checks"]["unbalanced"]
    assert outcome(itc, itc["routes"]["Q-learning"]) == "review"
    assert (
        itc["routes"]["Q-learning"][-1]["read"]
        == itc["routes"]["Retry rules"][-1]["read"]
    )
    with pytest.raises(ValueError):
        route(itc["reads"]["initial"], itc["flags"], lambda _: Action.ACCEPT, None)


def test_quarter_identity_and_units(cases):
    maruti = next(c for c in cases if c["id"] == "Maruti-Suzuki")
    assert maruti["unit"] == "millions"
    assert maruti["reads"]["initial"]["fields"]["Q2FY27/revenue"] == "53355.50"
    hul = next(c for c in cases if c["id"] == "hul")
    assert hul["dates"][1] == "2024-09-30"
    initial = hul["reads"]["initial"]
    assert initial["fields"]["Q2FY25/revenue"] == "15730.00"
    assert initial["missing_rows"] == ["fx", "own_use"]
    assert hul["reads"]["initial/TARGETED_RETRY"]["checks"]["unbalanced"]
    assert hul["expected"]["Q2FY26/revenue"] == "16241.00"


def test_replay_frozen_agent_without_labels(cases, tmp_path):
    settings = Settings()
    trained, history = train(settings)
    path = tmp_path / "agent.json"
    path.write_text(json.dumps(snapshot(trained, settings, history, [])))
    agent, _ = frozen_table(path)
    assert not agent.q.flags.writeable and not agent.visits.flags.writeable
    for c in cases:
        saved = c.pop("routes")
        del c["expected"]
        assert replay(c, agent) == saved
    tata = next(c for c in cases if c["id"] == "tata-consumer")
    del tata["reads"]["initial/CHANGE_PROMPT"]
    trace = replay(tata, agent)["Q-learning"]
    assert outcome(tata, trace) == "unobserved"
    assert len(trace) == 1


def test_unrecorded_actions_never_inherit_a_score(cases):
    missing = deepcopy(next(c for c in cases if c["id"] == "tata-consumer"))
    missing["routes"]["Q-learning"] = missing["routes"]["Q-learning"][:1]
    assert summarize_study([missing])[-1]["after_one_retry"] is None


def test_rejects_incompatible_tables(tmp_path):
    base = snapshot(QTable(), Settings(), [], [])
    path = tmp_path / "table.json"
    for edits in [
        {"actions": []},
        {"cells": []},
        {"cells": [{"state": [-1, 1, 1, 1, 1], "action": 1, "q": 2, "visits": 2}]},
    ]:
        path.write_text(json.dumps({**base, **edits}))
        with pytest.raises(ValueError):
            frozen_table(path)


def test_real_filing_dashboard():
    app = AppTest.from_file("app.py", default_timeout=15).run()
    app.switch_page("pages/3_Real_filings.py").run()
    assert not app.exception
    assert app.selectbox[0].value == "Tata Consumer Products"
    changes = app.dataframe[-1].value
    assert list(changes["Last read"]) == list(changes["Reference"])
    assert list(changes["First read"]) != list(changes["Reference"])
    app.radio[0].set_value("Retry rules").run()
    assert list(app.dataframe[-1].value["Last read"]) != list(changes["Reference"])
    app.segmented_control[0].set_value("Follow-up").run()
    assert not app.exception and "105 / 108" in app.dataframe[0].value["Matches"].values
    app.selectbox[0].select("ITC").run()
    app.toggle[0].set_value(False).run()
    assert not app.exception and len(app.dataframe[-1].value) == 36
