"""Game rules and persistence: budget, hidden test set, one final submission."""
import json
import os
import sqlite3
import time
from contextlib import closing
from functools import lru_cache

from . import engine
from .scenarios import SCENARIOS, make_data

SCHEMA = """
CREATE TABLE IF NOT EXISTS campaigns(id INTEGER PRIMARY KEY, scenario TEXT, seed INTEGER, budget INTEGER,
  spent INTEGER DEFAULT 0, submitted_exp INTEGER, report TEXT, created REAL);
CREATE TABLE IF NOT EXISTS experiments(id INTEGER PRIMARY KEY, campaign_id INTEGER, config TEXT, cost INTEGER,
  result TEXT, warnings TEXT, created REAL);
"""


class GameError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


@lru_cache(maxsize=8)
def _data(name, seed):
    return make_data(name, seed)


def connect():
    con = sqlite3.connect(os.environ.get("MODELLAB_DB", "modellab.db"))
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def list_scenarios():
    return [{"id": k, "title": v["title"], "blurb": v["blurb"], "budget": v["budget"], "n_dev": v["n_dev"],
             "n_features": v["gen"]["n_features"], "imbalanced": v["imbalanced"]} for k, v in SCENARIOS.items()]


def new_campaign(scenario, seed=0):
    if scenario not in SCENARIOS:
        raise GameError("not_found", f"Unknown scenario '{scenario}'.")
    with closing(connect()) as con, con:
        cur = con.execute("INSERT INTO campaigns(scenario,seed,budget,created) VALUES(?,?,?,?)",
                          (scenario, seed, SCENARIOS[scenario]["budget"], time.time()))
        cid = cur.lastrowid
    return get_campaign(cid)


def _campaign_row(con, cid):
    row = con.execute("SELECT * FROM campaigns WHERE id=?", (cid,)).fetchone()
    if row is None:
        raise GameError("not_found", "Campaign not found.")
    return row


def get_campaign(cid):
    with closing(connect()) as con:
        c = _campaign_row(con, cid)
        exps = [{"id": r["id"], "config": json.loads(r["config"]), "cost": r["cost"],
                 "result": json.loads(r["result"]), "warnings": json.loads(r["warnings"])}
                for r in con.execute("SELECT * FROM experiments WHERE campaign_id=? ORDER BY id", (cid,))]
    s = SCENARIOS[c["scenario"]]
    best = {}
    for e in exps:
        m = e["config"]["metric"]
        if m not in best or e["result"]["cv_mean"] > best[m]["cv_mean"]:
            best[m] = {"id": e["id"], "cv_mean": e["result"]["cv_mean"]}
    return {"id": c["id"], "scenario": c["scenario"], "title": s["title"], "blurb": s["blurb"],
            "imbalanced": s["imbalanced"], "n_dev": s["n_dev"], "n_features": s["gen"]["n_features"],
            "seed": c["seed"], "budget": c["budget"], "spent": c["spent"], "credits_left": c["budget"] - c["spent"],
            "experiments": exps, "best": best, "submitted": c["submitted_exp"] is not None,
            "report": json.loads(c["report"]) if c["report"] else None}


def preflight(cid, raw):
    c = get_campaign(cid)
    try:
        cfg, warnings = engine.normalize(raw, c["n_features"], c["imbalanced"], c["n_dev"])
    except engine.ConfigError as e:
        raise GameError("invalid_config", str(e))
    price = engine.cost(cfg)
    return {"config": cfg, "cost": price, "warnings": warnings, "credits_left": c["credits_left"],
            "affordable": price <= c["credits_left"], "locked": c["submitted"]}


def run_experiment(cid, raw):
    pf = preflight(cid, raw)
    if pf["locked"]:
        raise GameError("locked", "This campaign already has a final submission.")
    if not pf["affordable"]:
        raise GameError("insufficient_credits", f"This costs {pf['cost']} credits but you have {pf['credits_left']}.")
    c = get_campaign(cid)
    X, y, _, _ = _data(c["scenario"], c["seed"])
    try:
        result = engine.run(pf["config"], X, y, c["seed"])
    except Exception as e:  # a failed run costs nothing
        raise GameError("run_failed", f"The experiment failed and no credits were charged: {e}")
    with closing(connect()) as con, con:
        cur = con.execute("UPDATE campaigns SET spent=spent+? WHERE id=? AND spent+?<=budget AND submitted_exp IS NULL",
                          (pf["cost"], cid, pf["cost"]))
        if cur.rowcount == 0:
            raise GameError("insufficient_credits", "Credits changed while the experiment ran. Nothing was charged.")
        con.execute("INSERT INTO experiments(campaign_id,config,cost,result,warnings,created) VALUES(?,?,?,?,?,?)",
                    (cid, json.dumps(pf["config"]), pf["cost"], json.dumps(result), json.dumps(pf["warnings"]), time.time()))
    return get_campaign(cid)


def submit(cid, exp_id):
    c = get_campaign(cid)
    if c["submitted"]:
        raise GameError("locked", "This campaign already has a final submission.")
    exp = next((e for e in c["experiments"] if e["id"] == exp_id), None)
    if exp is None:
        raise GameError("not_found", "That experiment does not belong to this campaign.")
    X, y, Xt, yt = _data(c["scenario"], c["seed"])
    cfg = exp["config"]
    test = engine.final_test(cfg, X, y, Xt, yt, c["seed"])
    cv, primary = exp["result"]["cv_mean"], test[cfg["metric"]]
    gap = cv - primary
    verdict = []
    if gap > 0.08:
        verdict.append("Your validation score was optimistic: it overstated real performance by more than 0.08. Look for leakage or a validation set too small to trust.")
    elif gap < -0.08:
        verdict.append("Your validation score was pessimistic. Small validation sets can understate how well a model really does.")
    else:
        verdict.append("Your validation score was a fair estimate of real performance.")
    if c["imbalanced"] and test["accuracy"] - test["balanced_accuracy"] > 0.15:
        verdict.append(f"Accuracy was {test['accuracy']:.3f} but balanced accuracy was only {test['balanced_accuracy']:.3f}: the model rarely catches the rare class, so the headline accuracy is misleading.")
    quality = test["balanced_accuracy"] if c["imbalanced"] else primary
    report = {"experiment_id": exp_id, "config": cfg, "metric": cfg["metric"], "cv_score": cv, "test_score": primary,
              "gap": gap, "test_accuracy": test["accuracy"], "test_balanced_accuracy": test["balanced_accuracy"],
              "score": round(max(0.0, 100 * quality - 100 * max(0.0, gap - 0.05)), 1),
              "formula": "score = 100 x quality - 100 x max(0, (validation - test) - 0.05). Quality is the test balanced accuracy for imbalanced scenarios, otherwise the test score of your chosen metric.", "verdict": verdict}
    with closing(connect()) as con, con:
        cur = con.execute("UPDATE campaigns SET submitted_exp=?, report=? WHERE id=? AND submitted_exp IS NULL",
                          (exp_id, json.dumps(report), cid))
        if cur.rowcount == 0:
            raise GameError("locked", "This campaign already has a final submission.")
    return get_campaign(cid)
