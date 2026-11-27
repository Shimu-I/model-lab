import pytest
from fastapi.testclient import TestClient

from modellab import engine, game
from modellab.scenarios import make_data
from modellab.server import app


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_DB", str(tmp_path / "t.db"))


FAST = {"model": "forest", "n_estimators": 10}


@pytest.mark.parametrize("bad", [
    {"model": "svm"}, {"folds": 4}, {"select_k": 99999}, {"select_k": 0}, {"bogus": 1},
    {"model": "boosting", "class_weight": True}, {"C": -1}, {"scale": "yes"}, {"max_depth": True},
])
def test_invalid_configs_are_rejected_and_not_charged(bad):
    c = game.new_campaign("imbalance")
    with pytest.raises(game.GameError) as e:
        game.run_experiment(c["id"], bad)
    assert e.value.code == "invalid_config"
    assert game.get_campaign(c["id"])["spent"] == 0


def test_same_config_and_seed_give_identical_results():
    X, y, _, _ = make_data("imbalance", 0)
    cfg, _ = engine.normalize({"model": "tree", "max_depth": 4}, 20, True, 2000)
    a, b = engine.run(cfg, X, y, 0), engine.run(cfg, X, y, 0)
    for k in ("cv_mean", "cv_std", "train_score"):
        assert a[k] == b[k]


def test_budget_enforced_and_charged_exactly_once():
    c = game.new_campaign("imbalance")
    cid = c["id"]
    game.run_experiment(cid, {"model": "logreg"})
    assert game.get_campaign(cid)["spent"] == 1
    for _ in range(3):
        game.run_experiment(cid, {**FAST, "model": "boosting", "n_estimators": 10})
    assert game.get_campaign(cid)["spent"] == 13
    with pytest.raises(game.GameError) as e:
        game.run_experiment(cid, {"model": "boosting", "n_estimators": 10})
    assert e.value.code == "insufficient_credits"
    state = game.get_campaign(cid)
    assert state["spent"] == 13 and len(state["experiments"]) == 4


def test_leakage_scenario_leaky_config_is_more_optimistic_than_clean():
    gaps = {}
    for name, inside in (("leaky", False), ("clean", True)):
        cid = game.new_campaign("leakage")["id"]
        s = game.run_experiment(cid, {"select_k": 20, "select_inside_cv": inside})
        s = game.submit(cid, s["experiments"][0]["id"])
        gaps[name] = s["report"]["gap"]
    assert gaps["leaky"] > gaps["clean"] + 0.15
    assert gaps["leaky"] > 0.15


def test_submit_once_and_campaign_locks():
    cid = game.new_campaign("imbalance")["id"]
    eid = game.run_experiment(cid, {"model": "logreg"})["experiments"][0]["id"]
    assert game.submit(cid, eid)["report"]["test_score"] > 0
    for call in (lambda: game.submit(cid, eid), lambda: game.run_experiment(cid, {"model": "logreg"})):
        with pytest.raises(game.GameError) as e:
            call()
        assert e.value.code == "locked"


def test_test_scores_hidden_before_submission():
    cid = game.new_campaign("imbalance")["id"]
    state = game.run_experiment(cid, {"model": "logreg"})
    assert state["report"] is None and "test" not in str(state["experiments"][0]["result"]).lower()


def test_api_end_to_end_and_static_page():
    client = TestClient(app)
    assert len(client.get("/api/scenarios").json()) == 2
    cid = client.post("/api/campaigns", json={"scenario": "imbalance"}).json()["id"]
    pf = client.post(f"/api/campaigns/{cid}/preflight", json={"config": {"model": "logreg"}}).json()
    assert pf["cost"] == 1 and any(w["code"] == "metric" for w in pf["warnings"])
    assert client.post(f"/api/campaigns/{cid}/preflight", json={"config": {"folds": 7}}).status_code == 422
    s = client.post(f"/api/campaigns/{cid}/experiments", json={"config": {"model": "logreg"}}).json()
    r = client.post(f"/api/campaigns/{cid}/submit", json={"experiment_id": s["experiments"][0]["id"]})
    assert r.status_code == 200 and r.json()["report"]["verdict"]
    assert client.get("/api/campaigns/9999").status_code == 404
    assert "ModelLab" in client.get("/").text


def test_accuracy_trap_is_not_rewarded():
    scores = {}
    for name, cfg in (("trap", {"model": "logreg"}),
                      ("careful", {"model": "logreg", "metric": "balanced_accuracy", "class_weight": True})):
        cid = game.new_campaign("imbalance")["id"]
        eid = game.run_experiment(cid, cfg)["experiments"][0]["id"]
        scores[name] = game.submit(cid, eid)["report"]
    assert scores["careful"]["score"] > scores["trap"]["score"] + 5
    assert "misleading" in " ".join(scores["trap"]["verdict"])
