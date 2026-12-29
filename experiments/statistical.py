"""Statistical analysis utilities for Stage 6 experiments.

This module provides statistical tools for rigorous analysis of experiment
results, including:

- Inference from repeated cross-validation (corrected resampled t-test and
  confidence interval)
- Hypothesis tests for independent samples (Wilcoxon signed-rank, Mann-Whitney)
- Multiple comparison correction (Holm-Bonferroni)
- Effect size estimation (Cliff's delta)

These tools implement the Statistical Analysis Protocol specified in
the Phase 4 experiment plan.

Statistical Analysis Protocol
-----------------------------
1. Cross-validation: repeated stratified 5-fold CV, every run with its own split
2. Paired tests: corrected resampled t-test (Nadeau and Bengio, 2003) on the
   scores of the shared (run, fold) splits
3. Correction: Holm-Bonferroni for multiple comparisons
4. Effect sizes: Cliff's delta with standard thresholds
5. Uncertainty: 95% confidence intervals with the same variance correction

Scores of a repeated cross-validation are not independent: they come from one
dataset, and any two folds share most of their training rows. Functions that
take them therefore require a ``(n_runs, n_folds)`` score matrix, which carries
the fold count the correction needs and keeps the scores of two methods paired
when a fold failed (its entry is NaN). The correction itself is the library's
(:mod:`encoding_atlas.benchmark.statistical`), so the published atlas and
:class:`encoding_atlas.benchmark.EncodingBenchmark` report the same statistics.
:func:`wilcoxon_test` and :func:`mann_whitney_test` are for independent
samples, such as one value per encoding.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, List, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from encoding_atlas.benchmark.statistical import (
    corrected_resampled_ci,
    corrected_resampled_ttest,
    corrected_standard_error,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Hypothesis Testing
# =============================================================================


def wilcoxon_test(
    scores_a: NDArray[np.floating],
    scores_b: NDArray[np.floating],
) -> Tuple[float, float]:
    """Perform paired Wilcoxon signed-rank test.

    Tests whether there is a significant difference between two sets of
    paired scores. The pairs must be independent (e.g., one per
    configuration); compare cross-validation folds with
    :func:`compare_cv_scores`.

    Parameters
    ----------
    scores_a : array-like
        Scores from method A.
    scores_b : array-like
        Scores from method B. Must have the same length as scores_a.

    Returns
    -------
    statistic : float
        The Wilcoxon test statistic.
    p_value : float
        Two-sided p-value for the test.

    Notes
    -----
    - Requires independent pairs
    - Non-parametric: doesn't assume normal distribution
    - Use Holm-Bonferroni correction when doing multiple comparisons

    Examples
    --------
    >>> scores_enc1 = np.array([0.85, 0.87, 0.84, 0.86, 0.88])
    >>> scores_enc2 = np.array([0.80, 0.82, 0.79, 0.81, 0.83])
    >>> stat, p = wilcoxon_test(scores_enc1, scores_enc2)
    """
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)

    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"Arrays must have same length: {len(scores_a)} vs {len(scores_b)}"
        )

    # Check for zero differences (Wilcoxon can't handle identical scores)
    differences = scores_a - scores_b
    if np.allclose(differences, 0):
        # No difference detected
        return 0.0, 1.0

    try:
        result = stats.wilcoxon(scores_a, scores_b)
        return float(result.statistic), float(result.pvalue)
    except ValueError as e:
        # Can happen with very small samples or identical values
        logger.warning("Wilcoxon test failed: %s", str(e))
        return 0.0, 1.0


def mann_whitney_test(
    scores_a: NDArray[np.floating],
    scores_b: NDArray[np.floating],
) -> Tuple[float, float, float]:
    """Perform Mann-Whitney U test for independent samples.

    Used for comparing encoding families (e.g., equivariant vs general)
    where samples are not paired.

    Parameters
    ----------
    scores_a : array-like
        Scores from group A.
    scores_b : array-like
        Scores from group B.

    Returns
    -------
    statistic : float
        The Mann-Whitney U statistic.
    p_value : float
        Two-sided p-value for the test.
    rank_biserial : float
        Effect size (rank-biserial correlation). Range [-1, 1].

    Notes
    -----
    The rank-biserial correlation is computed as:
        r = 2*U / (n1*n2) - 1

    Effect size interpretation:
    - |r| < 0.1: negligible
    - |r| < 0.3: small
    - |r| < 0.5: medium
    - |r| >= 0.5: large
    """
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)

    result = stats.mannwhitneyu(scores_a, scores_b, alternative='two-sided')
    statistic = float(result.statistic)
    p_value = float(result.pvalue)

    # Compute rank-biserial correlation as effect size
    n1, n2 = len(scores_a), len(scores_b)
    rank_biserial = 2 * statistic / (n1 * n2) - 1

    return statistic, p_value, float(rank_biserial)


# =============================================================================
# Multiple Comparison Correction
# =============================================================================


def holm_bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05,
) -> List[bool]:
    """Apply Holm-Bonferroni correction for multiple comparisons.

    The Holm-Bonferroni method is a step-down procedure that controls
    the family-wise error rate while being less conservative than the
    standard Bonferroni correction.

    Parameters
    ----------
    p_values : list of float
        Raw p-values from multiple hypothesis tests.
    alpha : float, default=0.05
        Significance level (family-wise error rate).

    Returns
    -------
    rejected : list of bool
        For each p-value, True if null hypothesis is rejected.

    Notes
    -----
    Procedure:
    1. Sort p-values in ascending order: p₁ ≤ p₂ ≤ ... ≤ pₙ
    2. For rank k, reject if pₖ < α/(n - k + 1)
    3. Stop at first non-rejection; all subsequent are non-significant

    With 16 encodings, there are C(16,2) = 120 pairwise comparisons.
    Without correction, ~6 would appear significant by chance at α=0.05.

    Examples
    --------
    >>> p_values = [0.001, 0.03, 0.04, 0.05]
    >>> rejected = holm_bonferroni_correction(p_values)
    >>> rejected  # [True, True, False, False] (with thresholds 0.0125, 0.0167, ...)
    """
    n = len(p_values)
    if n == 0:
        return []

    # Sort p-values and track original indices
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    rejected = [False] * n

    for k, (idx, p) in enumerate(zip(sorted_indices, sorted_p)):
        # Holm-Bonferroni threshold for rank k (0-indexed)
        threshold = alpha / (n - k)

        if p < threshold:
            rejected[idx] = True
        else:
            # Stop at first non-rejection
            break

    n_rejected = sum(rejected)
    logger.debug(
        "Holm-Bonferroni: %d/%d null hypotheses rejected at α=%.3f",
        n_rejected, n, alpha
    )

    return rejected


# =============================================================================
# Effect Size Estimation
# =============================================================================


def cliffs_delta(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
) -> float:
    """Compute Cliff's delta effect size.

    Cliff's delta is a non-parametric effect size measure that quantifies
    how often values in one group are larger than values in another.

    Parameters
    ----------
    x : array-like
        Scores from group X.
    y : array-like
        Scores from group Y.

    Returns
    -------
    delta : float
        Cliff's delta, in range [-1, 1].
        - δ = +1: all x > all y
        - δ = -1: all x < all y
        - δ = 0: distributions are identical

    Notes
    -----
    Effect size interpretation (Vargha & Delaney thresholds):
    - |δ| < 0.147: negligible
    - |δ| < 0.33: small
    - |δ| < 0.474: medium
    - |δ| >= 0.474: large

    Cliff's delta is the difference in dominance:
        δ = (n_more - n_less) / (n_x * n_y)

    where n_more = count(x_i > y_j) and n_less = count(x_i < y_j).

    Examples
    --------
    >>> x = np.array([0.90, 0.92, 0.88, 0.91, 0.89])
    >>> y = np.array([0.80, 0.82, 0.78, 0.81, 0.79])
    >>> delta = cliffs_delta(x, y)  # Should be close to 1.0 (x dominates)
    """
    x = np.asarray(x)
    y = np.asarray(y)

    n_x, n_y = len(x), len(y)

    if n_x == 0 or n_y == 0:
        return 0.0

    # Count dominance relations
    more = 0
    less = 0

    for xi in x:
        for yi in y:
            if xi > yi:
                more += 1
            elif xi < yi:
                less += 1

    delta = (more - less) / (n_x * n_y)
    return float(delta)


def interpret_cliffs_delta(delta: float) -> str:
    """Interpret Cliff's delta effect size.

    Parameters
    ----------
    delta : float
        Cliff's delta value.

    Returns
    -------
    str
        Effect size category: 'negligible', 'small', 'medium', or 'large'.
    """
    abs_delta = abs(delta)

    if abs_delta < 0.147:
        return "negligible"
    elif abs_delta < 0.33:
        return "small"
    elif abs_delta < 0.474:
        return "medium"
    else:
        return "large"


# =============================================================================
# Inference From Repeated Cross-Validation
# =============================================================================


def cv_score_matrix(dataset_result: Mapping[str, Any]) -> NDArray[np.float64]:
    """Per-fold test accuracies of a Stage 6 dataset result.

    Parameters
    ----------
    dataset_result : mapping
        One dataset's entry of a Stage 6a or 6b result.

    Returns
    -------
    np.ndarray, shape (n_runs, n_folds)
        Accuracy of every (run, fold), NaN where the fold failed.

    Raises
    ------
    ValueError
        If two runs record the same ``cv_fold_seed``. Such results repeat one
        split, so their runs are not repetitions of the cross-validation and
        no interval or test computed from them is valid.
    """
    runs = dataset_result.get("runs", [])
    seeds = [run["cv_fold_seed"] for run in runs if run.get("cv_fold_seed") is not None]
    if len(set(seeds)) < len(seeds):
        raise ValueError(
            "Runs share a cross-validation split (repeated cv_fold_seed). These "
            "results predate independent splits per run; regenerate Stage 6."
        )
    n_folds = max((len(run.get("folds", [])) for run in runs), default=0)
    matrix = np.full((len(runs), n_folds), np.nan)
    for i, run in enumerate(runs):
        for j, fold in enumerate(run.get("folds", [])):
            accuracy = fold.get("test_accuracy")
            if accuracy is not None and fold.get("status") != "failed":
                matrix[i, j] = float(accuracy)
    return matrix


def _as_score_matrix(scores: Any) -> NDArray[np.float64]:
    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(
            f"Cross-validation scores must have shape (n_runs, n_folds), got {matrix.shape}"
        )
    return matrix


def finite_scores(scores: Any) -> NDArray[np.float64]:
    """The scores of a ``(n_runs, n_folds)`` matrix without failed folds."""
    matrix = _as_score_matrix(scores)
    return matrix[np.isfinite(matrix)]


def compute_ci_metrics(scores: Any, confidence: float = 0.95) -> dict[str, float]:
    """Mean, standard deviation and confidence interval of an accuracy.

    Parameters
    ----------
    scores : array-like, shape (n_runs, n_folds)
        Cross-validation accuracies; NaN marks a failed fold.
    confidence : float, default=0.95
        Nominal coverage of the interval.

    Returns
    -------
    dict
        ``mean``, ``std`` (over scores, ddof=1), ``ci_lower`` and ``ci_upper``
        (:func:`encoding_atlas.benchmark.statistical.corrected_resampled_ci`,
        clipped to ``[0, 1]``). Entries that need more scores than there are
        are NaN.
    """
    matrix = _as_score_matrix(scores)
    values = finite_scores(matrix)
    result = {"mean": np.nan, "std": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}
    if values.size >= 1:
        result["mean"] = float(np.mean(values))
    if values.size >= 2:
        low, high = corrected_resampled_ci(
            values.tolist(), n_folds=matrix.shape[1], confidence=confidence
        )
        result["std"] = float(np.std(values, ddof=1))
        result["ci_lower"] = max(0.0, low)
        result["ci_upper"] = min(1.0, high)
    return result


def suite_mean_ci(
    score_matrices: Sequence[Any], confidence: float = 0.95
) -> Tuple[float, float]:
    """Confidence interval of an accuracy averaged over a fixed set of datasets.

    The estimate is the unweighted mean of the per-dataset mean accuracies.
    Datasets are independent, so its variance is the sum of the squared
    corrected standard errors over ``D**2``; the degrees of freedom follow
    Welch and Satterthwaite. The interval is conditional on these datasets: it
    says nothing about how the accuracy would vary over other datasets.

    Parameters
    ----------
    score_matrices : sequence of array-like, each (n_runs, n_folds)
        One score matrix per dataset.
    confidence : float, default=0.95
        Nominal coverage.

    Returns
    -------
    tuple of float
        ``(lower, upper)`` clipped to ``[0, 1]``; NaN if there is no dataset or
        a dataset has fewer than two scores.
    """
    matrices = [_as_score_matrix(m) for m in score_matrices]
    values = [finite_scores(m) for m in matrices]
    if not values or any(v.size < 2 for v in values):
        return np.nan, np.nan
    variances = np.array(
        [
            corrected_standard_error(v.tolist(), n_folds=m.shape[1]) ** 2
            for v, m in zip(values, matrices)
        ]
    )
    mean = float(np.mean([v.mean() for v in values]))
    total = float(variances.sum())
    half = 0.0
    if total > 0.0:
        dof = total**2 / float(sum(var**2 / (v.size - 1) for var, v in zip(variances, values)))
        half = float(stats.t.ppf(0.5 + confidence / 2.0, dof)) * math.sqrt(total) / len(values)
    return max(0.0, mean - half), min(1.0, mean + half)


def _paired_finite(
    scores_a: Any, scores_b: Any
) -> Tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Scores of the folds both methods completed, and the fold count."""
    a, b = _as_score_matrix(scores_a), _as_score_matrix(scores_b)
    if a.shape != b.shape:
        raise ValueError(f"Paired scores need equal shapes, got {a.shape} and {b.shape}")
    both = np.isfinite(a) & np.isfinite(b)
    return a[both], b[both], a.shape[1]


def compare_cv_scores(scores_a: Any, scores_b: Any) -> dict[str, Any]:
    """Compare two methods evaluated on the same repeated cross-validation.

    Parameters
    ----------
    scores_a, scores_b : array-like, shape (n_runs, n_folds)
        Scores of the two methods on identical splits. Folds that failed for
        either method are left out.

    Returns
    -------
    dict
        ``p_value`` of the corrected resampled t-test (1.0 with fewer than two
        shared folds), ``cliffs_delta`` (positive when A scores higher),
        ``effect_size`` and ``n_pairs``.
    """
    a, b, n_folds = _paired_finite(scores_a, scores_b)
    p_value = 1.0
    if a.size >= 2:
        _, p_value = corrected_resampled_ttest(a.tolist(), b.tolist(), n_folds=n_folds)
    delta = cliffs_delta(a, b)
    return {
        "p_value": p_value,
        "cliffs_delta": delta,
        "effect_size": interpret_cliffs_delta(delta),
        "n_pairs": int(a.size),
    }


def compare_cv_groups(group_a: Sequence[Any], group_b: Sequence[Any]) -> dict[str, Any]:
    """Compare the average scores of two groups of methods on shared splits.

    Every (run, fold) contributes one value per group — the mean score of the
    group's methods on that fold — so the methods of a group add no spurious
    observations. The two values are compared as in :func:`compare_cv_scores`.
    The methods are treated as fixed: the result concerns these groups.

    Parameters
    ----------
    group_a, group_b : sequence of array-like, each (n_runs, n_folds)
        Scores of each group's methods, all on identical splits. A fold that
        failed for any method is left out.

    Returns
    -------
    dict
        ``mean_a``, ``mean_b`` (NaN without a shared fold), ``p_value`` and
        ``n_pairs``.
    """
    if not group_a or not group_b:
        raise ValueError("Both groups need at least one method")
    mean_a, mean_b = (
        np.mean(np.stack([_as_score_matrix(m) for m in group]), axis=0)
        for group in (group_a, group_b)
    )
    a, b, _ = _paired_finite(mean_a, mean_b)
    comparison = compare_cv_scores(mean_a, mean_b)
    return {
        "mean_a": float(a.mean()) if a.size else np.nan,
        "mean_b": float(b.mean()) if b.size else np.nan,
        "p_value": comparison["p_value"],
        "n_pairs": comparison["n_pairs"],
    }


# =============================================================================
# Correlation Analysis
# =============================================================================


def spearman_correlation(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
) -> Tuple[float, float]:
    """Compute Spearman rank correlation coefficient.

    Used for measuring monotonic relationships between variables
    (e.g., accuracy vs circuit depth).

    Parameters
    ----------
    x : array-like
        First variable.
    y : array-like
        Second variable.

    Returns
    -------
    rho : float
        Spearman correlation coefficient, in range [-1, 1].
    p_value : float
        Two-sided p-value for testing non-correlation.

    Notes
    -----
    Interpretation:
    - |ρ| < 0.3: weak
    - |ρ| < 0.6: moderate
    - |ρ| >= 0.6: strong
    """
    x = np.asarray(x)
    y = np.asarray(y)

    result = stats.spearmanr(x, y)
    return float(result.correlation), float(result.pvalue)


def kendall_tau(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
) -> Tuple[float, float]:
    """Compute Kendall's tau rank correlation.

    Used for measuring agreement between two rankings
    (e.g., VQC vs kernel encoding rankings).

    Parameters
    ----------
    x : array-like
        First ranking.
    y : array-like
        Second ranking.

    Returns
    -------
    tau : float
        Kendall's tau coefficient, in range [-1, 1].
    p_value : float
        Two-sided p-value for testing independence.

    Notes
    -----
    τ = 1: Perfect agreement
    τ = -1: Perfect disagreement
    τ = 0: No association
    """
    x = np.asarray(x)
    y = np.asarray(y)

    result = stats.kendalltau(x, y)
    return float(result.correlation), float(result.pvalue)


# =============================================================================
# Pairwise Comparison Analysis
# =============================================================================


def pairwise_comparisons(
    results: Mapping[str, Any],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare every pair of methods evaluated on the same cross-validation.

    Runs the corrected resampled t-test on all pairs, applies Holm-Bonferroni
    correction, and computes Cliff's delta effect sizes.

    Parameters
    ----------
    results : mapping
        Method name to its scores, each of shape ``(n_runs, n_folds)``.
    alpha : float, default=0.05
        Family-wise significance level.

    Returns
    -------
    dict
        Dictionary with comparison results:
        - 'pairs': list of dicts, each with:
            - 'method_a': str
            - 'method_b': str
            - 'p_value': float (raw)
            - 'significant': bool (after Holm-Bonferroni)
            - 'cliffs_delta': float
            - 'effect_size': str ('negligible', 'small', 'medium', 'large')
            - 'n_pairs': int (folds both methods completed)
        - 'n_significant': int
        - 'n_comparisons': int
    """
    names = list(results)
    pairs = [
        {
            "method_a": name_a,
            "method_b": name_b,
            **compare_cv_scores(results[name_a], results[name_b]),
        }
        for i, name_a in enumerate(names)
        for name_b in names[i + 1 :]
    ]
    significant = holm_bonferroni_correction([p["p_value"] for p in pairs], alpha=alpha)
    for pair, is_significant in zip(pairs, significant):
        pair["significant"] = is_significant
    return {
        "pairs": pairs,
        "n_significant": sum(significant),
        "n_comparisons": len(pairs),
    }


def compare_to_baselines(
    methods: Mapping[str, Any],
    baselines: Mapping[str, Any],
    alpha: float = 0.05,
) -> dict[Tuple[str, str], dict[str, Any]]:
    """Compare every method with every baseline on the same cross-validation.

    Holm-Bonferroni runs over the whole family of ``methods x baselines``. A
    comparison of the best-scoring method is therefore already corrected for
    having picked that method on these scores.

    Parameters
    ----------
    methods, baselines : mapping
        Name to scores, each of shape ``(n_runs, n_folds)``.
    alpha : float, default=0.05
        Family-wise significance level.

    Returns
    -------
    dict
        ``(method, baseline)`` to the record of :func:`compare_cv_scores` plus
        ``significant``.
    """
    records = {
        (method, baseline): compare_cv_scores(scores, baseline_scores)
        for method, scores in methods.items()
        for baseline, baseline_scores in baselines.items()
    }
    significant = holm_bonferroni_correction(
        [r["p_value"] for r in records.values()], alpha=alpha
    )
    for record, is_significant in zip(records.values(), significant):
        record["significant"] = is_significant
    return records
