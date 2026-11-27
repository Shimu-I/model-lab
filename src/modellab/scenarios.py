"""Synthetic scenarios with known ground truth. The test split is generated up front and stays hidden."""
from sklearn.datasets import make_classification

SCENARIOS = {
    "leakage": {
        "title": "The too-good-to-be-true score",
        "blurb": "120 patients, 1,500 lab markers, only 5 carry real signal. How you pick features decides whether your score is honest.",
        "budget": 14, "n_dev": 120, "n_test": 3000, "imbalanced": False,
        "gen": dict(n_features=1500, n_informative=5, n_redundant=0, class_sep=0.9, flip_y=0.02),
    },
    "imbalance": {
        "title": "95% accurate and useless",
        "blurb": "Only 5% of 2,000 transactions are fraud. A model that never flags fraud still looks excellent on accuracy.",
        "budget": 14, "n_dev": 2000, "n_test": 4000, "imbalanced": True,
        "gen": dict(n_features=20, n_informative=6, n_redundant=2, class_sep=0.8, weights=[0.95], flip_y=0.01),
    },
}


def make_data(name: str, seed: int = 0):
    s = SCENARIOS[name]
    X, y = make_classification(n_samples=s["n_dev"] + s["n_test"], random_state=seed, **s["gen"])
    d = s["n_dev"]
    return X[:d], y[:d], X[d:], y[d:]
