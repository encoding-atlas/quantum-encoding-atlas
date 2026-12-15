"""Nested cross-validation of the feature range (Stages 6a and 6b).

An encoding maps each feature to rotation angles, so the interval its
features are min-max scaled into sets how much of each rotation period the
data sweeps — the encoding's bandwidth. No single interval suits every
encoding: on the benchmark datasets the published ``[0, 2π]`` is the worst of
four candidates for every entangling feature map and close to the best for
angle encoding (``experiments/scaling_scan.py``). Evaluating every encoding at
one fixed interval therefore ranks the encodings by how well that interval
happens to suit them.

The classification stages instead treat the interval as a hyperparameter and
select it by nested cross-validation, the same way a classical model's
bandwidth would be selected:

- The *outer* folds are the stage's existing stratified folds. Each outer
  test fold is used once, to score the model refitted on its outer training
  set at the selected interval.
- Inside each outer training set, *inner* stratified folds score every
  candidate interval. The interval with the highest mean inner validation
  accuracy is selected; the outer test fold plays no part in the choice.
- Every transform — the PCA projection and the min-max scaling — is fitted on
  the training rows of the split it serves (:func:`experiments.datasets.preprocess_split`).

Ties are broken towards the wider interval, so the selection departs from the
conventional ``[0, 2π]`` only when the inner folds show an actual advantage.

The splits depend only on the dataset and the stage seed, never on the
encoding or the model, so every encoding and every classical baseline is
selected and scored on identical rows — the precondition for the paired tests
of the post-analysis.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from encoding_atlas.analysis.scaling import (
    DEFAULT_FEATURE_RANGES as _LIBRARY_FEATURE_RANGES,
)

#: A feature range ``(low, high)``.
FeatureRange = tuple[float, float]

#: The range every analysis stage has always used, and the tie-break target.
REFERENCE_RANGE: FeatureRange = (0.0, 2.0 * math.pi)

#: Candidate ranges: the library's grid (also that of ``screen_encodings``,
#: ``recommend_feature_range`` and ``experiments/scaling_scan.py``), so the
#: benchmark selects from exactly the ranges the library recommends from.
DEFAULT_FEATURE_RANGES: tuple[FeatureRange, ...] = tuple(
    (float(low), float(high)) for low, high in _LIBRARY_FEATURE_RANGES
)

#: Inner folds per outer training set.
DEFAULT_INNER_FOLDS = 3

# Mean inner accuracies are means of a few fractions; equal values may differ
# in the last bits depending on summation order. Comparing at this precision
# makes "equal" mean equal.
_SCORE_DECIMALS = 12


# ---------------------------------------------------------------------------
# Ranges
# ---------------------------------------------------------------------------


def normalize_feature_range(value: Any) -> FeatureRange:
    """Validate one range and return it as a ``(low, high)`` float tuple.

    Raises
    ------
    ValueError
        If ``value`` is not a pair of finite numbers with ``low < high``.
    """
    try:
        low, high = value
        low, high = float(low), float(high)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"A feature range must be a pair [low, high], got {value!r}.") from exc
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        raise ValueError(
            f"A feature range must be finite with low < high, got [{low}, {high}]."
        )
    return (low, high)


def normalize_feature_ranges(values: Any) -> tuple[FeatureRange, ...]:
    """Validate a candidate grid and return it sorted from narrowest to widest.

    Raises
    ------
    ValueError
        If the grid is empty, malformed, or contains a range twice.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError(f"feature_ranges must be a non-empty list of [low, high], got {values!r}.")
    ranges = [normalize_feature_range(v) for v in values]
    if len(set(ranges)) != len(ranges):
        raise ValueError(f"feature_ranges contains a duplicate range: {values!r}.")
    return tuple(sorted(ranges, key=_width_order))


def _width_order(feature_range: FeatureRange) -> tuple[float, float, float]:
    low, high = feature_range
    return (high - low, high, low)


def range_key(feature_range: Sequence[float]) -> str:
    """Canonical string identity of a range, used as a JSON object key.

    The key is the JSON encoding of ``[low, high]`` as floats, so it is exact,
    round-trips through :func:`parse_range_key`, and is the same for a list or
    a tuple.
    """
    low, high = normalize_feature_range(feature_range)
    return json.dumps([low, high])


def parse_range_key(key: str) -> FeatureRange:
    """Inverse of :func:`range_key`."""
    return normalize_feature_range(json.loads(key))


def range_label(feature_range: Sequence[float]) -> str:
    """Human-readable label such as ``"[0, π/4]"`` for reports.

    The library's :func:`encoding_atlas.analysis.format_feature_range`, so the
    pipeline's reports and the guide label ranges identically.
    """
    from encoding_atlas.analysis.scaling import format_feature_range

    return format_feature_range(normalize_feature_range(feature_range))


def record_input_range(record: Mapping[str, Any]) -> FeatureRange:
    """Input range a property-stage record was measured at.

    Reads the record's ``input_range`` (or its result's). Records written
    before input ranges were recorded all used the reference range
    ``[0, 2π]``, so a record without one is read as that.
    """
    value = record.get("input_range")
    if value is None:
        value = (record.get("result") or {}).get("input_range")
    return REFERENCE_RANGE if value is None else normalize_feature_range(value)


def reference_range_records(records: Sequence[Mapping[str, Any]]) -> list[Any]:
    """The records measured at the reference range ``[0, 2π]``.

    Comparisons *across* configurations (reps scaling, depth correlations,
    width invariance, H3, H4) are made within this one shared input regime:
    only the benchmarked configurations are measured at the other ranges.
    """
    return [r for r in records if record_input_range(r) == REFERENCE_RANGE]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    """One train/evaluate split of a nested cross-validation.

    Attributes
    ----------
    outer_fold : int
        Index of the outer fold this split belongs to.
    inner_fold : int or None
        ``None`` for the outer split itself (train on the outer training set,
        evaluate on the outer test fold); otherwise the inner fold index.
    train_idx, eval_idx : np.ndarray
        Row indices into the full dataset.
    """

    outer_fold: int
    inner_fold: int | None
    train_idx: NDArray[np.intp]
    eval_idx: NDArray[np.intp]

    @property
    def is_outer(self) -> bool:
        """Whether this split scores the outer test fold."""
        return self.inner_fold is None


def nested_splits(
    y: NDArray[Any],
    *,
    n_outer: int,
    outer_seed: int,
    n_inner: int,
    inner_seed: Callable[[int], int],
) -> list[Split]:
    """Build the outer splits and, inside each, the inner splits.

    The outer splits are exactly those of
    :func:`experiments.datasets.get_cv_folds` for ``seed=outer_seed``:
    ``StratifiedKFold(n_outer, shuffle=True, random_state=outer_seed)``.
    Inner splits stratify the outer training rows with
    ``random_state=inner_seed(outer_fold)``.

    Parameters
    ----------
    y : np.ndarray, shape (n_samples,)
        Labels of the whole dataset.
    n_outer, n_inner : int
        Number of outer and inner folds (each at least 2).
    outer_seed : int
        Seed of the outer split.
    inner_seed : callable
        Maps an outer fold index to the seed of its inner split.

    Returns
    -------
    list[Split]
        For each outer fold, in order: its outer split followed by its
        ``n_inner`` inner splits.

    Raises
    ------
    ValueError
        If a fold count is below 2 or a class is too small to stratify.
    """
    from sklearn.model_selection import StratifiedKFold

    if n_outer < 2 or n_inner < 2:
        raise ValueError(f"n_outer and n_inner must be at least 2, got {n_outer} and {n_inner}.")
    labels = np.asarray(y)
    placeholder = np.zeros((labels.shape[0], 1))
    outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=outer_seed)

    splits: list[Split] = []
    for o, (train_idx, test_idx) in enumerate(outer.split(placeholder, labels)):
        splits.append(Split(o, None, train_idx.astype(np.intp), test_idx.astype(np.intp)))
        inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=inner_seed(o))
        for i, (inner_train, inner_eval) in enumerate(
            inner.split(placeholder[train_idx], labels[train_idx])
        ):
            splits.append(
                Split(
                    o,
                    i,
                    train_idx[inner_train].astype(np.intp),
                    train_idx[inner_eval].astype(np.intp),
                )
            )
    return splits


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def select_feature_range(
    inner_scores: Mapping[FeatureRange, Sequence[float]],
) -> FeatureRange:
    """Pick the range with the best mean inner validation score.

    Parameters
    ----------
    inner_scores : mapping
        Range to its validation scores (one per inner fold). Ranges with no
        score are not eligible.

    Returns
    -------
    tuple of float
        The selected range. Ties — means equal to 12 decimal places — go to
        the wider range, then to the higher upper bound.

    Raises
    ------
    ValueError
        If no range has a score, or a score is not finite.
    """
    eligible: list[tuple[float, FeatureRange]] = []
    for feature_range, scores in inner_scores.items():
        values = [float(s) for s in scores]
        if not values:
            continue
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Non-finite inner score for range {feature_range}: {values}")
        eligible.append((round(float(np.mean(values)), _SCORE_DECIMALS), feature_range))
    if not eligible:
        raise ValueError("No feature range has an inner validation score.")
    return max(eligible, key=lambda item: (item[0], _width_order(item[1])))[1]
