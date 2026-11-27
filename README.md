# ModelLab: The AI Research Strategist

A strategy game where you run **real** scikit-learn experiments under a limited credit budget and defend your final model against a hidden test set. Local only, free, CPU only.

## Run on Ubuntu

```bash
git clone <your-repo-url> modellab && cd modellab
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # 16 tests
uvicorn modellab.server:app              # open http://127.0.0.1:8000
```

## Measured vs simulated

| Measured (real runs) | Simulated (game mechanics) |
|---|---|
| Cross-validation scores, train scores, hidden test scores, runtime, Python-heap peak | Credit budget and credit prices, game score |

Memory is `tracemalloc` peak: Python allocations only, so it underestimates native library memory.

## Architecture

`engine.py` (validate, run, measure; no web imports) → `game.py` (budget, hidden test set, SQLite persistence) → `server.py` (FastAPI) → `web/index.html` (plain HTML/CSS/JS).

## Scenarios (synthetic, known ground truth)

- **The too-good-to-be-true score:** 120 rows, 1,500 features, 5 informative. Selecting features on all rows before cross-validation gives validation 0.867 against hidden test 0.637 (gap +0.230). Selecting inside folds gives 0.625 against 0.637 (gap -0.012). Seed 0, logistic regression, top 20 features, measured on the author's test run.
- **95% accurate and useless:** 5% positives. A plain logistic regression has test accuracy 0.963 but balanced accuracy 0.667. Scoring uses balanced accuracy here, so the accuracy trap is not rewarded.

## Scoring

`score = 100 x quality - 100 x max(0, (validation - test) - 0.05)`, where quality is test balanced accuracy for imbalanced scenarios and the test score of the chosen metric otherwise.

## Known limitations

- Experiments run synchronously (a few seconds each); there is no background queue.
- A run that crashes is not stored and not charged, so there is no failed-run history.
- Two synthetic scenarios, four model families, one hidden test set per seed.
- Experiment-selection policy research (Stage 5/9) and neural-network extensions are not implemented.
- No visual regression testing was done; the interface was not inspected in a browser by the author of this code.
- No license chosen yet.
