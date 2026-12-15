"""Nested cross-validation primitives: ranges, splits and the selection rule."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from experiments.datasets import get_cv_folds
from experiments.nested_cv import (
    DEFAULT_FEATURE_RANGES,
    DEFAULT_INNER_FOLDS,
    REFERENCE_RANGE,
    Split,
    nested_splits,
    normalize_feature_range,
    normalize_feature_ranges,
    parse_range_key,
    range_key,
    range_label,
    select_feature_range,
)

PI = math.pi


class TestRanges:
    def test_defaults(self) -> None:
        assert REFERENCE_RANGE == (0.0, 2 * PI)
        assert DEFAULT_FEATURE_RANGES == (
            (0.0, PI / 4),
            (0.0, PI / 2),
            (0.0, PI),
            (0.0, 2 * PI),
        )
        assert DEFAULT_INNER_FOLDS == 3
        assert (
            normalize_feature_ranges(list(DEFAULT_FEATURE_RANGES))
            == DEFAULT_FEATURE_RANGES
        )

    def test_grid_is_sorted_narrowest_first(self) -> None:
        grid = normalize_feature_ranges([[0, 2 * PI], [0, PI / 4], [1, 2], [0, PI]])
        assert grid == ((0.0, PI / 4), (1.0, 2.0), (0.0, PI), (0.0, 2 * PI))

    @pytest.mark.parametrize(
        "value",
        [
            [0, 0],
            [1, 0],
            [0, float("inf")],
            [float("nan"), 1],
            [0],
            "ab",
            None,
            [0, 1, 2],
        ],
    )
    def test_invalid_range(self, value: object) -> None:
        with pytest.raises(ValueError):
            normalize_feature_range(value)

    @pytest.mark.parametrize("value", [[], "abc", None, [[0, 1], [0, 1.0]]])
    def test_invalid_grid(self, value: object) -> None:
        with pytest.raises(ValueError):
            normalize_feature_ranges(value)

    @pytest.mark.parametrize("feature_range", [*DEFAULT_FEATURE_RANGES, (-1.5, 2.25)])
    def test_key_round_trips_exactly(self, feature_range: tuple[float, float]) -> None:
        key = range_key(feature_range)
        assert parse_range_key(key) == feature_range
        assert key == range_key(list(feature_range))
        assert key == json.dumps([float(feature_range[0]), float(feature_range[1])])

    @pytest.mark.parametrize(
        ("feature_range", "label"),
        [
            ((0.0, PI / 4), "[0, π/4]"),
            ((0.0, PI / 2), "[0, π/2]"),
            ((0.0, PI), "[0, π]"),
            ((0.0, 2 * PI), "[0, 2π]"),
            ((-PI, PI), "[-π, π]"),
            ((0.0, 1.0), "[0, 1]"),
        ],
    )
    def test_label(self, feature_range: tuple[float, float], label: str) -> None:
        assert range_label(feature_range) == label


class TestNestedSplits:
    @pytest.fixture()
    def labels(self) -> np.ndarray:
        rng = np.random.default_rng(0)
        return (rng.uniform(size=61) < 0.4).astype(int)

    def _splits(self, y: np.ndarray, n_outer: int = 5, n_inner: int = 3) -> list[Split]:
        return nested_splits(
            y,
            n_outer=n_outer,
            outer_seed=44,
            n_inner=n_inner,
            inner_seed=lambda o: 1000 + o,
        )

    def test_outer_splits_are_the_stage_folds(self, labels: np.ndarray) -> None:
        """The outer folds are exactly get_cv_folds' folds for the same seed, so
        paired comparisons with earlier results use the same test rows."""
        X = np.arange(labels.size, dtype=float)[:, None]
        reference = get_cv_folds(X, labels, n_folds=5, seed=44)
        outer = [s for s in self._splits(labels) if s.is_outer]
        assert len(outer) == 5
        for split, (X_train, X_test, _, _) in zip(outer, reference):
            assert np.array_equal(split.train_idx, X_train[:, 0].astype(int))
            assert np.array_equal(split.eval_idx, X_test[:, 0].astype(int))

    def test_layout(self, labels: np.ndarray) -> None:
        splits = self._splits(labels)
        assert len(splits) == 5 * (1 + 3)
        for o in range(5):
            block = splits[4 * o : 4 * o + 4]
            assert block[0].is_outer and block[0].outer_fold == o
            assert [s.inner_fold for s in block[1:]] == [0, 1, 2]
            assert all(s.outer_fold == o for s in block)

    def test_inner_splits_partition_the_outer_training_set(
        self, labels: np.ndarray
    ) -> None:
        splits = self._splits(labels)
        for o in range(5):
            outer = splits[4 * o]
            inner = splits[4 * o + 1 : 4 * o + 4]
            evaluated = np.concatenate([s.eval_idx for s in inner])
            assert sorted(evaluated) == sorted(outer.train_idx)
            for s in inner:
                # No inner split ever touches the outer test fold.
                assert not set(s.train_idx) & set(outer.eval_idx)
                assert not set(s.eval_idx) & set(outer.eval_idx)
                assert not set(s.train_idx) & set(s.eval_idx)
                assert sorted(np.concatenate([s.train_idx, s.eval_idx])) == sorted(
                    outer.train_idx
                )

    def test_inner_splits_are_stratified(self, labels: np.ndarray) -> None:
        overall = labels.mean()
        for s in self._splits(labels):
            assert abs(labels[s.eval_idx].mean() - overall) < 0.15

    def test_inner_seed_controls_inner_splits(self, labels: np.ndarray) -> None:
        a = nested_splits(
            labels, n_outer=5, outer_seed=44, n_inner=3, inner_seed=lambda o: 1
        )
        b = nested_splits(
            labels, n_outer=5, outer_seed=44, n_inner=3, inner_seed=lambda o: 2
        )
        assert all(
            np.array_equal(x.eval_idx, y.eval_idx) for x, y in zip(a, b) if x.is_outer
        )
        assert any(
            not np.array_equal(x.eval_idx, y.eval_idx)
            for x, y in zip(a, b)
            if not x.is_outer
        )

    def test_deterministic(self, labels: np.ndarray) -> None:
        for x, y in zip(self._splits(labels), self._splits(labels)):
            assert np.array_equal(x.train_idx, y.train_idx)
            assert np.array_equal(x.eval_idx, y.eval_idx)

    @pytest.mark.parametrize(("n_outer", "n_inner"), [(1, 3), (5, 1)])
    def test_fold_counts_validated(
        self, labels: np.ndarray, n_outer: int, n_inner: int
    ) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            self._splits(labels, n_outer=n_outer, n_inner=n_inner)


class TestSelection:
    A, B, C = (0.0, PI / 4), (0.0, PI), (0.0, 2 * PI)

    def test_best_mean_wins(self) -> None:
        assert (
            select_feature_range(
                {self.A: [0.9, 0.8], self.B: [0.7, 0.7], self.C: [0.5]}
            )
            == self.A
        )

    def test_ties_go_to_the_wider_range(self) -> None:
        assert (
            select_feature_range({self.A: [0.8], self.B: [0.8], self.C: [0.6]})
            == self.B
        )
        assert (
            select_feature_range({self.A: [0.7], self.B: [0.6], self.C: [0.7]})
            == self.C
        )

    def test_ties_are_decided_at_twelve_decimals(self) -> None:
        """Means equal up to summation-order rounding are equal."""
        # The same scores in another order: their means may differ in the
        # last bit, but they are the same score and the tie rule applies.
        assert (
            select_feature_range({self.A: [0.1, 0.2, 0.3], self.C: [0.3, 0.2, 0.1]})
            == self.C
        )
        assert select_feature_range({self.A: [0.5 + 1e-13], self.C: [0.5]}) == self.C
        assert select_feature_range({self.A: [0.5 + 1e-11], self.C: [0.5]}) == self.A

    def test_ranges_without_scores_are_not_eligible(self) -> None:
        assert select_feature_range({self.A: [], self.B: [0.1]}) == self.B

    def test_no_scores(self) -> None:
        with pytest.raises(ValueError, match="No feature range"):
            select_feature_range({self.A: [], self.B: []})
        with pytest.raises(ValueError, match="No feature range"):
            select_feature_range({})

    def test_non_finite_score(self) -> None:
        with pytest.raises(ValueError, match="Non-finite"):
            select_feature_range({self.A: [float("nan")]})
