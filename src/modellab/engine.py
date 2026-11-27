"""Real ML experiments: validate a config, run it, measure it. Imports nothing from the web layer."""
import time
import tracemalloc

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

MODELS = ("logreg", "tree", "forest", "boosting")
METRICS = ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc")
BASE_COST = {"logreg": 1, "tree": 1, "forest": 3, "boosting": 4}
DEFAULTS = dict(model="logreg", scale=True, select_k=None, select_inside_cv=True, metric="accuracy",
                folds=5, class_weight=False, max_depth=None, n_estimators=100, C=1.0)


class ConfigError(ValueError):
    pass


def _int(cfg, key, lo, hi, allow_none=False):
    v = cfg[key]
    if v is None and allow_none:
        return
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ConfigError(f"{key} must be a whole number from {lo} to {hi}.")


def normalize(raw: dict, n_features: int, imbalanced: bool, n_dev: int):
    """Return (clean config, warnings). Raise ConfigError for configs that cannot run."""
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ConfigError(f"Unknown setting(s): {', '.join(sorted(unknown))}.")
    cfg = {**DEFAULTS, **raw}
    if cfg["model"] not in MODELS:
        raise ConfigError(f"model must be one of {', '.join(MODELS)}.")
    if cfg["metric"] not in METRICS:
        raise ConfigError(f"metric must be one of {', '.join(METRICS)}.")
    if cfg["folds"] not in (3, 5, 10):
        raise ConfigError("folds must be 3, 5 or 10.")
    _int(cfg, "n_estimators", 10, 300)
    _int(cfg, "max_depth", 1, 30, True)
    _int(cfg, "select_k", 1, n_features, True)
    c = cfg["C"]
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0.001 <= c <= 100:
        raise ConfigError("C must be a number from 0.001 to 100.")
    for key in ("scale", "select_inside_cv", "class_weight"):
        if not isinstance(cfg[key], bool):
            raise ConfigError(f"{key} must be true or false.")
    if cfg["class_weight"] and cfg["model"] == "boosting":
        raise ConfigError("Gradient boosting has no class-weight option here. Turn it off or pick another model.")
    w = []
    if cfg["select_k"] and not cfg["select_inside_cv"]:
        w.append({"code": "leakage", "level": "warning", "text": "Features are chosen using all rows before cross-validation. Validation rows influence the selection, so the score will be optimistic (data leakage)."})
    if imbalanced and cfg["metric"] == "accuracy":
        w.append({"code": "metric", "level": "warning", "text": "Accuracy can look high on imbalanced data even when the model misses the rare class. Consider balanced accuracy or macro-F1."})
    if cfg["model"] == "tree" and cfg["max_depth"] is None:
        w.append({"code": "depth", "level": "note", "text": "An unlimited-depth tree can memorise the training data. Compare train and validation scores."})
    if n_dev < 200:
        w.append({"code": "small", "level": "note", "text": f"Only {n_dev} rows: validation scores will be noisy, so small differences between experiments may not be real."})
    return cfg, w


def cost(cfg: dict) -> int:
    """Credit price. A simulated game mechanic, not a measurement."""
    return BASE_COST[cfg["model"]] + (1 if cfg["folds"] == 10 else 0)


def build_model(cfg, seed, with_selector=True):
    cw = "balanced" if cfg["class_weight"] else None
    m = cfg["model"]
    if m == "logreg":
        clf = LogisticRegression(C=cfg["C"], max_iter=2000, class_weight=cw)
    elif m == "tree":
        clf = DecisionTreeClassifier(max_depth=cfg["max_depth"], class_weight=cw, random_state=seed)
    elif m == "forest":
        clf = RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"], class_weight=cw, n_jobs=1, random_state=seed)
    else:
        clf = GradientBoostingClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"] or 3, random_state=seed)
    steps = []
    if cfg["scale"]:
        steps.append(StandardScaler())
    if with_selector and cfg["select_k"]:
        steps.append(SelectKBest(f_classif, k=cfg["select_k"]))
    return make_pipeline(*steps, clf)


def _prepare(cfg, X, y):
    """For the deliberate-leak option: select features on ALL rows. Otherwise selection lives inside the pipeline."""
    if cfg["select_k"] and not cfg["select_inside_cv"]:
        sel = SelectKBest(f_classif, k=cfg["select_k"]).fit(X, y)
        return sel.transform(X), sel.transform, False
    return X, (lambda a: a), True


def run(cfg: dict, X, y, seed: int = 0) -> dict:
    Xe, _, inside = _prepare(cfg, X, y)
    tracemalloc.start()
    t0 = time.perf_counter()
    model = build_model(cfg, seed, with_selector=inside)
    cv = StratifiedKFold(cfg["folds"], shuffle=True, random_state=seed)
    scores = cross_val_score(model, Xe, y, cv=cv, scoring=cfg["metric"])
    model.fit(Xe, y)
    train = get_scorer(cfg["metric"])(model, Xe, y)
    seconds = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"metric": cfg["metric"], "cv_mean": float(scores.mean()), "cv_std": float(scores.std()),
            "train_score": float(train), "gap": float(train - scores.mean()),
            "seconds": round(seconds, 3), "peak_python_mb": round(peak / 1e6, 2)}


def final_test(cfg, X_dev, y_dev, X_test, y_test, seed=0) -> dict:
    Xe, tf, inside = _prepare(cfg, X_dev, y_dev)
    model = build_model(cfg, seed, with_selector=inside).fit(Xe, y_dev)
    Xt = tf(X_test)
    return {m: float(get_scorer(m)(model, Xt, y_test)) for m in {cfg["metric"], "accuracy", "balanced_accuracy"}}
