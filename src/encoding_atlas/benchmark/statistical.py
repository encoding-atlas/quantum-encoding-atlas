"""Statistical tests for benchmark comparison.

Provides the corrected resampled t-test and confidence interval for
cross-validation scores, paired Wilcoxon signed-rank testing for independent
scores, Holm-Bonferroni correction across the family of pairwise comparisons,
and Cliff's delta effect sizes — the same methodology used to produce the
empirical atlas.

Cross-validation scores are not independent
-------------------------------------------
The ``n_runs * n_folds`` scores of a repeated k-fold cross-validation come from
one dataset: any two folds share most of their training rows, and every row is
tested once per run. A test or interval that treats the scores as independent
therefore shrinks its standard error by ``1 / sqrt(n_runs * n_folds)`` although
repeating the cross-validation adds no data, and reports significance for
models that are equally good once ``n_runs`` is large enough.

Nadeau and Bengio (2003) replace the variance factor ``1 / J`` of ``J`` scores
by ``1 / J + n_test / n_train``, which for k-fold cross-validation is
``1 / J + 1 / (k - 1)``. The second term does not vanish as runs are added.
:func:`corrected_standard_error`, :func:`corrected_resampled_ci` and
:func:`corrected_resampled_ttest` implement that correction; Bouckaert and
Frank (2004) recommend it for repeated k-fold cross-validation.

References
----------
Nadeau, C., & Bengio, Y. (2003). Inference for the Generalization Error.
*Machine Learning*, 52, 239-281.

Bouckaert, R. R., & Frank, E. (2004). Evaluating the Replicability of
Significance Tests for Comparing Learning Algorithms. *PAKDD 2004*, 3-12.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Cliff's delta magnitude thresholds (Romano et al., 2006).
_CLIFF_THRESHOLDS = ((0.147, "negligible"), (0.33, "small"), (0.474, "medium"))


def _validated_scores(scores: Sequence[float], n_folds: int) -> NDArray[np.float64]:
    """Return ``scores`` as a float array after checking it can be analysed."""
    if isinstance(n_folds, bool) or not isinstance(n_folds, (int, np.integer)):
        raise TypeError(f"n_folds must be an integer, got {n_folds!r}")
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"scores must be one-dimensional, got shape {values.shape}")
    if values.size < 2:
        raise ValueError(f"at least 2 scores are required, got {values.size}")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite; drop failed folds first")
    return values


def corrected_standard_error(scores: Sequence[float], *, n_folds: int) -> float:
    """Standard error of the mean of (repeated) k-fold cross-validation scores.

    ``sqrt((1 / J + 1 / (k - 1)) * var(scores))`` for ``J`` scores of a
    ``k``-fold cross-validation (Nadeau and Bengio, 2003), where
    ``1 / (k - 1)`` is the ratio of test to training rows.

    Parameters
    ----------
    scores : sequence of float
        One score per (run, fold), or one paired score difference per
        (run, fold). Every run must use its own split of the data: repeating
        one split adds copies, not scores.
    n_folds : int
        Folds per run (``k``), not the number of scores.

    Returns
    -------
    float
        The corrected standard error; ``0.0`` when all scores are equal.

    Raises
    ------
    ValueError
        If ``n_folds < 2``, or there are fewer than 2 or non-finite scores.
    """
    values = _validated_scores(scores, n_folds)
    if np.all(values == values[0]):
        return 0.0
    variance = float(np.var(values, ddof=1))
    return math.sqrt((1.0 / values.size + 1.0 / (n_folds - 1)) * variance)


def corrected_resampled_ci(
    scores: Sequence[float], *, n_folds: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Confidence interval for the mean of cross-validation scores.

    A Student-t interval with :func:`corrected_standard_error` and ``J - 1``
    degrees of freedom. It targets the expected score of a model trained on
    ``(k - 1) / k`` of a dataset of this size, so its width does not shrink to
    zero as runs are added. The correction is an approximation, and so is the
    coverage.

    Parameters
    ----------
    scores : sequence of float
        One score per (run, fold), each run with its own split.
    n_folds : int
        Folds per run (``k``).
    confidence : float, default=0.95
        Nominal coverage, strictly between 0 and 1.

    Returns
    -------
    tuple of float
        ``(low, high)``, not clipped to the range of the score.

    Examples
    --------
    >>> scores = [0.8, 0.9, 0.85, 0.75, 0.9]
    >>> low, high = corrected_resampled_ci(scores, n_folds=5)
    >>> round(low, 3), round(high, 3)
    (0.719, 0.961)
    """
    from scipy.stats import t as student_t

    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    values = _validated_scores(scores, n_folds)
    mean = float(values.mean())
    half = corrected_standard_error(scores, n_folds=n_folds) * float(
        student_t.ppf(0.5 + confidence / 2.0, values.size - 1)
    )
    return mean - half, mean + half


def corrected_resampled_ttest(
    scores_a: Sequence[float], scores_b: Sequence[float], *, n_folds: int
) -> tuple[float, float]:
    """Paired t-test for two models scored on the same cross-validation folds.

    The corrected resampled t-test of Nadeau and Bengio (2003): the mean
    paired difference over :func:`corrected_standard_error`, referred to a
    Student-t distribution with ``J - 1`` degrees of freedom.

    Parameters
    ----------
    scores_a, scores_b : sequence of float
        Scores of the two models, paired by (run, fold).
    n_folds : int
        Folds per run (``k``).

    Returns
    -------
    tuple of float
        ``(statistic, p_value)``, two-sided. Identical scores give
        ``(0.0, 1.0)``. A constant non-zero difference has no estimated
        variance and gives the limit ``(+/-inf, 0.0)``.

    Raises
    ------
    ValueError
        If the lists differ in length, or as in
        :func:`corrected_standard_error`.
    """
    from scipy.stats import t as student_t

    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    differences = _validated_scores(scores_a, n_folds) - _validated_scores(
        scores_b, n_folds
    )
    if np.all(differences == 0.0):
        return 0.0, 1.0
    mean = float(differences.mean())
    error = corrected_standard_error(differences.tolist(), n_folds=n_folds)
    if error == 0.0:
        return math.copysign(math.inf, mean), 0.0
    statistic = mean / error
    return statistic, float(2.0 * student_t.sf(abs(statistic), differences.size - 1))


def wilcoxon_test(
    scores_a: list[float],
    scores_b: list[float],
) -> tuple[float, float]:
    """Perform a paired Wilcoxon signed-rank test on two score lists.

    The test assumes the pairs are independent, e.g. one pair of mean scores
    per dataset. The folds of a cross-validation are not; compare those with
    :func:`corrected_resampled_ttest`.

    Returns ``(statistic, p_value)``. If all paired differences are zero
    (identical scores), returns ``(0.0, 1.0)`` rather than raising, so a sweep
    of comparisons does not abort on ties.
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:  # pragma: no cover - scipy is a hard dependency
        raise ImportError("scipy required for statistical tests") from exc

    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    if all(a == b for a, b in zip(scores_a, scores_b)):
        return 0.0, 1.0

    stat, p_value = wilcoxon(scores_a, scores_b)
    return float(stat), float(p_value)


def cliffs_delta(scores_a: list[float], scores_b: list[float]) -> tuple[float, str]:
    """Compute Cliff's delta effect size and its magnitude label.

    Cliff's delta is ``(#(a > b) - #(a < b)) / (n_a * n_b)`` over all pairs,
    a non-parametric, sign-based effect size in ``[-1, 1]``. The magnitude
    label follows Romano et al. (2006): negligible / small / medium / large.
    """
    if not scores_a or not scores_b:
        return 0.0, "negligible"

    greater = sum(a > b for a in scores_a for b in scores_b)
    less = sum(a < b for a in scores_a for b in scores_b)
    delta = (greater - less) / (len(scores_a) * len(scores_b))

    magnitude = "large"
    for threshold, label in _CLIFF_THRESHOLDS:
        if abs(delta) < threshold:
            magnitude = label
            break
    return float(delta), magnitude


def holm_bonferroni(pvalues: dict[Any, float]) -> dict[Any, float]:
    """Apply Holm-Bonferroni step-down correction to a family of p-values.

    Parameters
    ----------
    pvalues : dict
        Mapping of comparison key -> raw p-value.

    Returns
    -------
    dict
        Mapping of the same keys -> corrected p-value (monotone, clipped to 1).
    """
    if not pvalues:
        return {}

    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    corrected: dict[Any, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(items):
        adjusted = min(1.0, (m - rank) * p)
        running_max = max(running_max, adjusted)  # enforce monotonicity
        corrected[key] = running_max
    return corrected


def compare_encodings(
    results: dict[str, list[float]],
) -> dict[str, dict[str, tuple[float, float]]]:
    """Compare all encoding pairs with the Wilcoxon test (raw p-values).

    Returns a nested mapping ``name_a -> name_b -> (statistic, p_value)`` for
    each unordered pair. Retained for backward compatibility; like
    :func:`wilcoxon_test` it assumes independent pairs. See
    :func:`compare_encodings_corrected` for the full analysis, including of
    cross-validation scores.
    """
    names = list(results.keys())
    comparisons: dict[str, dict[str, tuple[float, float]]] = {}
    for i, name_a in enumerate(names):
        comparisons[name_a] = {}
        for name_b in names[i + 1 :]:
            comparisons[name_a][name_b] = wilcoxon_test(
                results[name_a], results[name_b]
            )
    return comparisons


def compare_encodings_corrected(
    results: dict[str, list[float]],
    *,
    alpha: float = 0.05,
    n_folds: int | None = None,
) -> dict[str, Any]:
    """Full pairwise comparison: paired test + Holm-Bonferroni + Cliff's delta.

    Parameters
    ----------
    results : dict
        Mapping of encoding name -> list of paired scores. All lists must have
        equal length and the same order. A score that is not finite marks a
        failed evaluation; a pair of encodings is compared on the entries both
        of them have.
    alpha : float, default=0.05
        Family-wise significance level used to flag ``significant`` pairs.
    n_folds : int or None, default=None
        Folds per run when the scores come from (repeated) k-fold
        cross-validation. Pairs are then compared with
        :func:`corrected_resampled_ttest`. ``None`` states that the scores are
        independent (e.g. one per dataset) and uses :func:`wilcoxon_test`,
        which is not valid for cross-validation folds.

    Returns
    -------
    dict
        ``{"n_comparisons": int, "alpha": float, "test": str, "pairs": [...]}``
        where ``test`` is ``"corrected_resampled_t"`` or ``"wilcoxon"`` and
        each pair record holds the two encodings, raw and corrected p-values,
        the test statistic, Cliff's delta with magnitude, the mean-score
        difference, the number of paired scores ``n_scores``, and a
        ``significant`` boolean (corrected p < alpha). Encodings sharing fewer
        than two scores cannot be tested and get ``p_value = 1.0``.

    Raises
    ------
    ValueError
        If the score lists differ in length.
    """
    names = list(results.keys())
    if len({len(scores) for scores in results.values()}) > 1:
        raise ValueError("all score lists must have equal length")
    raw: dict[tuple[str, str], dict[str, Any]] = {}

    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            paired = [
                (float(x), float(y))
                for x, y in zip(results[name_a], results[name_b])
                if math.isfinite(x) and math.isfinite(y)
            ]
            a = [x for x, _ in paired]
            b = [y for _, y in paired]
            if len(paired) < 2:
                stat, p_value = 0.0, 1.0
            elif n_folds is None:
                stat, p_value = wilcoxon_test(a, b)
            else:
                stat, p_value = corrected_resampled_ttest(a, b, n_folds=n_folds)
            delta, magnitude = cliffs_delta(a, b)
            mean_diff = (sum(a) / len(a) - sum(b) / len(b)) if paired else 0.0
            raw[(name_a, name_b)] = {
                "encoding_a": name_a,
                "encoding_b": name_b,
                "statistic": stat,
                "p_value": p_value,
                "cliffs_delta": delta,
                "effect_magnitude": magnitude,
                "mean_difference": mean_diff,
                "n_scores": len(paired),
            }

    corrected = holm_bonferroni({key: rec["p_value"] for key, rec in raw.items()})

    pairs = []
    for key, rec in raw.items():
        rec["p_value_corrected"] = corrected[key]
        rec["significant"] = corrected[key] < alpha
        pairs.append(rec)
    pairs.sort(key=lambda r: r["p_value_corrected"])

    return {
        "n_comparisons": len(pairs),
        "alpha": alpha,
        "test": "wilcoxon" if n_folds is None else "corrected_resampled_t",
        "pairs": pairs,
    }
