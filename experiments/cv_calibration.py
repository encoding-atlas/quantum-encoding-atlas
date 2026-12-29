#!/usr/bin/env python
"""How often do tests on cross-validation scores report a difference that is not there?

Every trial draws a new dataset of 160 rows with one informative feature and,
for each of two models, six noise features of its own. Both models are the
same RBF-SVM, and exchanging their noise features leaves the joint
distribution unchanged, so their expected accuracies are equal by construction
and every rejection is a false positive.

Three procedures are applied to the same repeated 5-fold cross-validation:

- the Wilcoxon signed-rank test over all (run, fold) scores, as if independent;
- the same test over ten copies of a single split, which is what repeating a
  deterministic model on fixed folds amounts to;
- the corrected resampled t-test
  (:func:`encoding_atlas.benchmark.corrected_resampled_ttest`).

The coverage of the matching 95% confidence intervals is measured against the
mean accuracy of models trained on 128 rows (the size of a training fold) and
scored on 4000 fresh rows. ``docs/concepts/statistical-comparison.md`` quotes
the output.

Usage
-----
::

    python -m experiments.cv_calibration
    python -m experiments.cv_calibration --trials 200 --workers 4
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.typing import NDArray

N_ROWS = 160
N_FOLDS = 5
N_NOISE = 6
CLASS_SHIFT = 1.2
RUN_COUNTS = (1, 10, 20)
ALPHA = 0.05
SEED = 20261229


def _draw(
    rng: np.random.Generator, n_rows: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    """Features of model A and model B, and the labels they share."""
    y = rng.integers(0, 2, n_rows)
    signal = y[:, None] * CLASS_SHIFT + rng.normal(size=(n_rows, 1))
    a, b = (np.hstack([signal, rng.normal(size=(n_rows, N_NOISE))]) for _ in range(2))
    return a, b, y


def _trial(trial: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Scores of both models, shape ``(max(RUN_COUNTS) * N_FOLDS,)`` each."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.svm import SVC

    rng = np.random.default_rng((SEED, 0, trial))
    X_a, X_b, y = _draw(rng, N_ROWS)
    scores: list[tuple[float, ...]] = []
    for _ in range(max(RUN_COUNTS)):
        folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=int(rng.integers(2**31)))
        for train, test in folds.split(X_a, y):
            scores.append(
                tuple(
                    float(np.mean(SVC().fit(X[train], y[train]).predict(X[test]) == y[test]))
                    for X in (X_a, X_b)
                )
            )
    a, b = np.array(scores).T
    return a, b


def _true_accuracy(repeat: int) -> float:
    """Accuracy on fresh data of a model trained on one training fold's rows."""
    from sklearn.svm import SVC

    rng = np.random.default_rng((SEED, 1, repeat))
    X, _, y = _draw(rng, N_ROWS * (N_FOLDS - 1) // N_FOLDS)
    X_new, _, y_new = _draw(rng, 4000)
    return float(np.mean(SVC().fit(X, y).predict(X_new) == y_new))


def main(argv: list[str] | None = None) -> int:
    """Run the study and print its table."""
    from encoding_atlas.benchmark import (
        corrected_resampled_ci,
        corrected_resampled_ttest,
        wilcoxon_test,
    )

    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    with ProcessPoolExecutor(args.workers) as pool:
        trials = list(pool.map(_trial, range(args.trials), chunksize=8))
        truth = float(np.mean(list(pool.map(_true_accuracy, range(2000), chunksize=20))))

    def rate(rejections: list[bool]) -> str:
        return f"{100 * float(np.mean(rejections)):5.1f}%"

    error = 100 * math.sqrt(ALPHA * (1 - ALPHA) / args.trials)
    print(f"{args.trials} trials of two equally accurate models, true accuracy {truth:.4f}")
    print(f"False positives at a nominal 5% (Monte Carlo s.e. {error:.1f}%)")
    copies = [
        wilcoxon_test(a[:N_FOLDS].tolist() * 10, b[:N_FOLDS].tolist() * 10)[1] < ALPHA
        for a, b in trials
    ]
    print(f"  Wilcoxon,    one split copied 10 times  {rate(copies)}")
    for runs in RUN_COUNTS:
        n = runs * N_FOLDS
        pairs = [(a[:n].tolist(), b[:n].tolist()) for a, b in trials]
        naive = [wilcoxon_test(a, b)[1] < ALPHA for a, b in pairs]
        corrected = [
            corrected_resampled_ttest(a, b, n_folds=N_FOLDS)[1] < ALPHA for a, b in pairs
        ]
        print(f"  {runs:2d} x {N_FOLDS}-fold: Wilcoxon {rate(naive)}   corrected t {rate(corrected)}")

    print("Coverage of nominal 95% confidence intervals for the mean accuracy")
    for runs in RUN_COUNTS:
        n = runs * N_FOLDS
        naive_hits, corrected_hits = [], []
        for a, _ in trials:
            scores = a[:n]
            half = 1.96 * scores.std(ddof=1) / math.sqrt(n)
            naive_hits.append(bool(abs(scores.mean() - truth) <= half))
            low, high = corrected_resampled_ci(scores.tolist(), n_folds=N_FOLDS)
            corrected_hits.append(low <= truth <= high)
        print(
            f"  {runs:2d} x {N_FOLDS}-fold: independent {rate(naive_hits)}   "
            f"corrected {rate(corrected_hits)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
