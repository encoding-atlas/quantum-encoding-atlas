"""Inference from cross-validation scores (Nadeau & Bengio, 2003).

Fold scores of a repeated k-fold cross-validation are dependent: they come
from one dataset and any two training sets overlap. These tests pin the
corrected variance to its formula and check, by simulation, the property it
exists for — two equally good models are not declared different.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from encoding_atlas.benchmark import (
    compare_encodings_corrected,
    corrected_resampled_ci,
    corrected_resampled_ttest,
    corrected_standard_error,
    wilcoxon_test,
)

NAN = float("nan")


class TestStandardError:
    def test_formula(self) -> None:
        scores = [0.8, 0.9, 0.85, 0.75, 0.9]
        variance = sum((s - 0.84) ** 2 for s in scores) / 4
        expected = math.sqrt((1 / 5 + 1 / 4) * variance)
        assert corrected_standard_error(scores, n_folds=5) == pytest.approx(expected)

    def test_fold_count_is_per_run_not_the_number_of_scores(self) -> None:
        scores = np.random.default_rng(0).normal(0.8, 0.05, 20).tolist()
        variance = float(np.var(scores, ddof=1))
        assert corrected_standard_error(scores, n_folds=5) == pytest.approx(
            math.sqrt((1 / 20 + 1 / 4) * variance)
        )

    def test_more_runs_do_not_drive_it_to_zero(self) -> None:
        """Copying one cross-validation leaves the test/train term in place."""
        one_run = [0.8, 0.9, 0.85, 0.75, 0.9]
        spread = float(np.std(one_run))  # limit of the sample std for many copies
        error = corrected_standard_error(one_run * 10_000, n_folds=5)
        assert error == pytest.approx(spread * math.sqrt(1 / 4), rel=1e-3)

    def test_equal_scores_have_exactly_zero_error(self) -> None:
        # The mean of three 0.1s is not exactly 0.1, so the naive variance is not 0.
        assert corrected_standard_error([0.1, 0.1, 0.1], n_folds=3) == 0.0

    @pytest.mark.parametrize(
        ("scores", "n_folds", "error", "message"),
        [
            ([0.5], 5, ValueError, "at least 2 scores"),
            ([], 5, ValueError, "at least 2 scores"),
            ([0.5, 0.6], 1, ValueError, "at least 2"),
            ([0.5, 0.6], 5.0, TypeError, "integer"),
            ([0.5, 0.6], True, TypeError, "integer"),
            ([0.5, NAN], 5, ValueError, "finite"),
            ([0.5, math.inf], 5, ValueError, "finite"),
            ([[0.5, 0.6]], 5, ValueError, "one-dimensional"),
        ],
    )
    def test_invalid_input(
        self, scores: list, n_folds: object, error: type[Exception], message: str
    ) -> None:
        with pytest.raises(error, match=message):
            corrected_standard_error(scores, n_folds=n_folds)  # type: ignore[arg-type]

    def test_numpy_integers_are_accepted(self) -> None:
        assert corrected_standard_error([0.5, 0.6], n_folds=np.int64(5)) > 0.0


class TestInterval:
    def test_hand_computed(self) -> None:
        # mean 0.84, variance 0.00425, error sqrt(0.45 * 0.00425), t(4) = 2.776445
        low, high = corrected_resampled_ci([0.8, 0.9, 0.85, 0.75, 0.9], n_folds=5)
        half = 2.7764451 * math.sqrt(0.45 * 0.00425)
        assert low == pytest.approx(0.84 - half, abs=1e-7)
        assert high == pytest.approx(0.84 + half, abs=1e-7)

    def test_approaches_the_classical_interval_without_overlap(self) -> None:
        """The correction is the test/train ratio; as it vanishes, so does it."""
        scores = np.random.default_rng(1).normal(0.8, 0.05, 12)
        classical = stats.t.interval(
            0.95, 11, loc=scores.mean(), scale=scores.std(ddof=1) / math.sqrt(12)
        )
        assert corrected_resampled_ci(
            scores.tolist(), n_folds=10**12
        ) == pytest.approx(classical)

    def test_confidence_widens_it(self) -> None:
        scores = [0.8, 0.9, 0.85]
        widths = [
            high - low
            for low, high in (
                corrected_resampled_ci(scores, n_folds=3, confidence=c)
                for c in (0.5, 0.9, 0.99)
            )
        ]
        assert widths == sorted(widths) and widths[0] < widths[2]

    def test_is_not_clipped(self) -> None:
        low, _ = corrected_resampled_ci([-3.0, 0.2, 0.4], n_folds=3)
        assert low < -3.0

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, NAN])
    def test_invalid_confidence(self, confidence: float) -> None:
        with pytest.raises(ValueError, match="confidence"):
            corrected_resampled_ci([0.1, 0.2], n_folds=2, confidence=confidence)


class TestTTest:
    def test_hand_computed(self) -> None:
        # differences 0.1, 0.1, 0.05: mean 1/12, variance 1/1200, factor 1/3 + 1/2
        statistic, p_value = corrected_resampled_ttest(
            [0.9, 0.8, 0.85], [0.8, 0.7, 0.8], n_folds=3
        )
        assert statistic == pytest.approx((1 / 12) / math.sqrt((5 / 6) / 1200))
        assert p_value == pytest.approx(2 * stats.t.sf(statistic, 2))

    def test_approaches_the_paired_t_test_without_overlap(self) -> None:
        rng = np.random.default_rng(2)
        a, b = rng.normal(0.8, 0.05, 15), rng.normal(0.78, 0.05, 15)
        reference = stats.ttest_rel(a, b)
        statistic, p_value = corrected_resampled_ttest(
            a.tolist(), b.tolist(), n_folds=10**12
        )
        assert statistic == pytest.approx(reference.statistic)
        assert p_value == pytest.approx(reference.pvalue)

    def test_swapping_the_models_flips_only_the_sign(self) -> None:
        a, b = [0.9, 0.8, 0.85, 0.7], [0.8, 0.75, 0.8, 0.72]
        forward = corrected_resampled_ttest(a, b, n_folds=4)
        backward = corrected_resampled_ttest(b, a, n_folds=4)
        assert forward[0] == pytest.approx(-backward[0])
        assert forward[1] == pytest.approx(backward[1])

    def test_agrees_with_the_interval_of_the_difference(self) -> None:
        a, b = [0.9, 0.8, 0.85, 0.7], [0.8, 0.75, 0.8, 0.72]
        _, p_value = corrected_resampled_ttest(a, b, n_folds=4)
        differences = [x - y for x, y in zip(a, b)]
        low, high = corrected_resampled_ci(
            differences, n_folds=4, confidence=1 - p_value
        )
        assert min(abs(low), abs(high)) == pytest.approx(0.0, abs=1e-12)

    def test_identical_scores(self) -> None:
        assert corrected_resampled_ttest([0.5, 0.6], [0.5, 0.6], n_folds=2) == (0, 1)

    def test_constant_difference_is_the_limit_of_vanishing_variance(self) -> None:
        a, b = [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]
        assert corrected_resampled_ttest(a, b, n_folds=3) == (math.inf, 0.0)
        assert corrected_resampled_ttest(b, a, n_folds=3) == (-math.inf, 0.0)

    def test_unequal_lengths(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            corrected_resampled_ttest([0.1, 0.2], [0.1, 0.2, 0.3], n_folds=2)

    def test_copies_of_a_run_are_not_evidence(self) -> None:
        """Ten copies of one 5-fold split must not turn noise into a finding."""
        a, b = [0.80, 0.85, 0.90, 0.80, 0.85], [0.80, 0.80, 0.90, 0.85, 0.75]
        assert wilcoxon_test(a, b)[1] > 0.5
        assert wilcoxon_test(a * 10, b * 10)[1] < 0.05
        assert corrected_resampled_ttest(a * 10, b * 10, n_folds=5)[1] > 0.4


class TestCalibration:
    """Two nearest-centroid classifiers with the same true accuracy.

    Both see one shared informative feature and their own i.i.d. noise
    features, so exchanging them leaves the joint distribution unchanged and
    every rejection is a false positive.
    """

    N_TRIALS, N_ROWS, N_FOLDS, N_RUNS = 400, 60, 5, 10

    @classmethod
    def _scores(cls, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        y = np.repeat([0, 1], cls.N_ROWS // 2)
        signal = y[:, None] + rng.normal(size=(cls.N_ROWS, 1))
        models = [
            np.hstack([signal, rng.normal(size=(cls.N_ROWS, 6))]) for _ in range(2)
        ]
        scores = np.empty((2, cls.N_RUNS * cls.N_FOLDS))
        per_class = cls.N_ROWS // 2
        for run in range(cls.N_RUNS):
            fold_of = np.concatenate(
                [rng.permutation(per_class) % cls.N_FOLDS for _ in range(2)]
            )
            for fold in range(cls.N_FOLDS):
                test = fold_of == fold
                for m, X in enumerate(models):
                    centre0 = X[~test & (y == 0)].mean(axis=0)
                    centre1 = X[~test & (y == 1)].mean(axis=0)
                    direction = centre1 - centre0
                    predicted = (X[test] - (centre0 + centre1) / 2) @ direction > 0
                    scores[m, run * cls.N_FOLDS + fold] = np.mean(predicted == y[test])
        return scores[0], scores[1]

    def test_false_positive_rate(self) -> None:
        rng = np.random.default_rng(20261229)
        corrected = naive = 0
        for _ in range(self.N_TRIALS):
            a, b = (s.tolist() for s in self._scores(rng))
            corrected += corrected_resampled_ttest(a, b, n_folds=self.N_FOLDS)[1] < 0.05
            naive += wilcoxon_test(a, b)[1] < 0.05
        # Four Monte Carlo standard errors above the nominal 5% is 9.4%.
        assert corrected / self.N_TRIALS <= 0.094
        assert naive / self.N_TRIALS > 0.30


class TestCompareEncodings:
    A = [0.90, 0.92, 0.88, 0.91, 0.90, 0.89]
    B = [0.70, 0.71, 0.69, 0.72, 0.70, 0.68]

    def test_fold_count_selects_the_corrected_test(self) -> None:
        out = compare_encodings_corrected({"a": self.A, "b": self.B}, n_folds=3)
        statistic, p_value = corrected_resampled_ttest(self.A, self.B, n_folds=3)
        (pair,) = out["pairs"]
        assert out["test"] == "corrected_resampled_t"
        assert (pair["statistic"], pair["p_value"]) == (statistic, p_value)
        assert pair["n_scores"] == 6
        assert pair["significant"] is True

    def test_independent_scores_keep_the_wilcoxon_test(self) -> None:
        out = compare_encodings_corrected({"a": self.A, "b": self.B})
        assert out["test"] == "wilcoxon"
        assert out["pairs"][0]["p_value"] == wilcoxon_test(self.A, self.B)[1]

    def test_failed_folds_leave_the_other_folds_paired(self) -> None:
        a, b = list(self.A), list(self.B)
        a[1], b[4] = NAN, NAN
        kept = [0, 2, 3, 5]
        (pair,) = compare_encodings_corrected({"a": a, "b": b}, n_folds=3)["pairs"]
        _, expected = corrected_resampled_ttest(
            [self.A[i] for i in kept], [self.B[i] for i in kept], n_folds=3
        )
        assert pair["p_value"] == expected
        assert pair["n_scores"] == 4
        assert pair["mean_difference"] == pytest.approx(
            np.mean([self.A[i] - self.B[i] for i in kept])
        )

    @pytest.mark.parametrize("n_folds", [None, 3])
    def test_pair_without_shared_scores_is_untestable(
        self, n_folds: int | None
    ) -> None:
        out = compare_encodings_corrected(
            {"a": [0.9, 0.8, NAN], "b": [NAN, 0.7, 0.6]}, n_folds=n_folds
        )
        (pair,) = out["pairs"]
        assert pair["p_value"] == 1.0
        assert pair["significant"] is False
        assert pair["n_scores"] == 1

    def test_unequal_lengths(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            compare_encodings_corrected({"a": self.A, "b": self.B[:-1]}, n_folds=3)
