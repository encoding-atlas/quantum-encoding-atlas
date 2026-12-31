"""Nested cross-validated classification for Stages 6a and 6b.

Stages 6a (VQC), 6b (quantum kernel SVM) and their classical baselines share
one protocol, implemented here once so that every model is selected and
scored identically:

1. Every run is one repetition of the cross-validation with its own split.
   For each, :func:`build_nested_features` splits the dataset into outer folds
   and, inside each outer training set, inner folds
   (:func:`experiments.nested_cv.nested_splits`), then preprocesses every
   split at every candidate feature range with transforms fitted on that
   split's training rows only (:func:`experiments.datasets.preprocess_split`).
2. A model-specific evaluator fits the model on every (run, split, range) and
   scores it on the split's evaluation rows: :func:`evaluate_vqc`,
   :func:`evaluate_kernel`, :func:`evaluate_baseline`.
3. :func:`assemble_nested_result` selects each (run, outer fold)'s range from
   its inner scores (:func:`experiments.nested_cv.select_feature_range`) and
   reports the outer-test metrics of the model refitted at that range. It
   also reports, for every candidate range, the outer-test accuracy of the
   model fitted at that range — the sensitivity of the result to the range —
   which for the reference range ``[0, 2π]`` is the protocol the atlas used
   before ranges were selected.

Confidence intervals account for the overlap between the training sets of the
folds and runs (:func:`experiments.statistical.compute_ci_metrics`).

When the grid holds a single range there is nothing to select and no inner
split is built: the stage evaluates that one range on the outer folds.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from experiments.nested_cv import (
    FeatureRange,
    Split,
    nested_splits,
    range_key,
    select_feature_range,
)

logger = logging.getLogger(__name__)

#: Description of the protocol recorded with every dataset result.
SELECTION_RULE = (
    "highest mean inner-fold validation accuracy; ties (equal to 12 decimals) "
    "go to the wider range"
)
PREPROCESSING_RULE = (
    "PCA projection (wine, breast_cancer, digits_01) and min-max scaling fitted "
    "on each split's training rows and applied to its evaluation rows"
)
REPETITION_RULE = (
    "every run repeats the cross-validation with its own outer and inner splits, "
    "shared by all encodings and classical baselines"
)
INTERVAL_RULE = (
    "95% Student-t interval with the Nadeau-Bengio variance factor "
    "1/(n_runs * n_folds) + 1/(n_folds - 1)"
)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


@dataclass
class NestedFeatures:
    """One run's nested splits of a dataset and their preprocessed features.

    Attributes
    ----------
    y : np.ndarray
        Labels of the whole dataset.
    splits : list[Split]
        Outer splits, each followed by its inner splits.
    ranges : tuple of FeatureRange
        Candidate ranges, narrowest first.
    features : dict
        ``(split_index, range) -> (X_train, X_eval)``.
    """

    y: NDArray[np.intp]
    splits: list[Split]
    ranges: tuple[FeatureRange, ...]
    features: dict[tuple[int, FeatureRange], tuple[NDArray[np.float64], NDArray[np.float64]]]

    @property
    def n_outer(self) -> int:
        """Number of outer folds."""
        return sum(1 for s in self.splits if s.is_outer)


def build_nested_features(
    dataset_name: str,
    X_raw: NDArray[np.floating],
    y: NDArray[np.intp],
    *,
    ranges: Sequence[FeatureRange],
    n_outer: int,
    outer_seed: int,
    n_inner: int,
    inner_seed: Callable[[int], int],
) -> NestedFeatures:
    """Split a dataset and preprocess every split at every candidate range.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset (decides whether a PCA projection is fitted).
    X_raw : np.ndarray, shape (n_samples, n_raw_features)
        Features from :func:`experiments.datasets.load_raw_dataset`.
    y : np.ndarray, shape (n_samples,)
        Labels.
    ranges : sequence of FeatureRange
        Candidate ranges, already validated (narrowest first).
    n_outer, n_inner : int
        Outer and inner fold counts.
    outer_seed : int
        Seed of the run's outer split (the stage's ``cv_fold_seed``).
    inner_seed : callable
        Outer fold index to the seed of its inner split.

    Returns
    -------
    NestedFeatures
    """
    from experiments.datasets import preprocess_split

    labels = np.asarray(y).astype(np.intp)
    ranges = tuple(ranges)
    splits = nested_splits(
        labels, n_outer=n_outer, outer_seed=outer_seed, n_inner=n_inner, inner_seed=inner_seed
    )
    if len(ranges) == 1:
        splits = [s for s in splits if s.is_outer]

    features: dict[tuple[int, FeatureRange], tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for index, split in enumerate(splits):
        scaled = preprocess_split(
            dataset_name, X_raw[split.train_idx], X_raw[split.eval_idx], ranges
        )
        for feature_range, pair in zip(ranges, scaled):
            features[(index, feature_range)] = pair
    return NestedFeatures(y=labels, splits=splits, ranges=ranges, features=features)


#: ``(split_index, range) -> (train_states, eval_states)`` of one run, each of
#: shape ``(n_rows, 2**n_qubits)``.
States = dict[
    tuple[int, FeatureRange], tuple[NDArray[np.complex128], NDArray[np.complex128]]
]


def encode_nested_features(
    encoding: Any,
    runs: Sequence[NestedFeatures],
    backend: str,
) -> list[States]:
    """Simulate the encoding on every run's training and evaluation features.

    A row of the dataset is scaled identically by every split whose training
    rows share its minimum and maximum, so the same feature vector recurs
    across splits and runs. Each distinct vector is simulated once.

    Returns
    -------
    list of dict
        One :data:`States` mapping per run.
    """
    from encoding_atlas.analysis._utils import simulate_encoding_statevectors_batch

    parts = [part for data in runs for pair in data.features.values() for part in pair]
    rows, index = np.unique(np.concatenate(parts), axis=0, return_inverse=True)
    index = index.reshape(-1)
    simulated = simulate_encoding_statevectors_batch(encoding, rows, backend=backend)

    states: list[States] = []
    start = 0
    for data in runs:
        run_states: States = {}
        for key, (train, evaluation) in data.features.items():
            middle = start + len(train)
            stop = middle + len(evaluation)
            run_states[key] = (simulated[index[start:middle]], simulated[index[middle:stop]])
            start = stop
        states.append(run_states)
    return states


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------


@dataclass
class FitOutcome:
    """A model fitted on one split at one range, scored on the split's evaluation rows.

    Attributes
    ----------
    status : str
        ``"success"`` or, for a VQC, ``"diverged"`` — both are scored — or
        ``"failed"``, which has no score.
    accuracy : float or None
        Accuracy on the evaluation rows.
    metrics : dict
        Further per-fit values reported for outer splits (training accuracy,
        precision, alignment, ...).
    error : str or None
        Why a ``"failed"`` fit failed.
    """

    status: str
    accuracy: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def scored(self) -> bool:
        """Whether the fit produced an accuracy."""
        return self.status != "failed" and self.accuracy is not None


#: ``(run, split_index, range) -> FitOutcome``.
Outcomes = dict[tuple[int, int, FeatureRange], FitOutcome]


def _classification_metrics(
    y_true: NDArray[np.intp], y_pred: NDArray[np.intp]
) -> dict[str, float]:
    """Precision, recall and F1 of the positive class, as Stage 6 always reported."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _accuracy(y_true: NDArray[np.intp], y_pred: NDArray[np.intp]) -> float:
    return float(np.mean(np.asarray(y_pred) == np.asarray(y_true)))


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------


def evaluate_vqc(
    runs: Sequence[NestedFeatures],
    states: Sequence[States],
    *,
    outer_seed: Callable[[int, int], int],
    inner_seed: Callable[[int, int], int],
    n_var_layers: Optional[int],
    lr: float,
    epochs: int,
) -> Outcomes:
    """Train a VQC on every (run, split, range) and score it.

    Parameters
    ----------
    runs : sequence of NestedFeatures
        Splits and labels of every run.
    states : sequence of States
        Encoded states of every run, from :func:`encode_nested_features`.
    outer_seed : callable
        ``(run, outer_fold) -> seed`` of the model trained on an outer split.
    inner_seed : callable
        ``(outer_fold_seed, inner_fold) -> seed`` of a model trained on an
        inner split. The seed does not depend on the range.
    n_var_layers : int or None
        Variational layers; ``None`` uses one per qubit, and at least two.
    lr, epochs : float, int
        Further classifier hyperparameters (:class:`experiments.vqc.VQCClassifier`).

    Returns
    -------
    Outcomes
    """
    from experiments.vqc import VQCTrainingJob, predict_from_states, train_vqc_batch

    keys: list[tuple[int, int, FeatureRange]] = []
    jobs: list[VQCTrainingJob] = []
    for run, data in enumerate(runs):
        for index, split in enumerate(data.splits):
            fold_seed = outer_seed(run, split.outer_fold)
            seed = fold_seed if split.is_outer else inner_seed(fold_seed, int(split.inner_fold))
            for feature_range in data.ranges:
                train_states, _ = states[run][(index, feature_range)]
                keys.append((run, index, feature_range))
                jobs.append(VQCTrainingJob(train_states, data.y[split.train_idx], seed))

    fits = train_vqc_batch(jobs, n_var_layers=n_var_layers, lr=lr, epochs=epochs)

    outcomes: Outcomes = {}
    for key, fit in zip(keys, fits):
        run, index, feature_range = key
        data = runs[run]
        split = data.splits[index]
        if fit.status == "failed":
            outcomes[key] = FitOutcome(status="failed", error=fit.error)
            continue
        train_states, eval_states = states[run][(index, feature_range)]
        y_eval = data.y[split.eval_idx]
        y_pred = predict_from_states(eval_states, fit.params)
        metrics: dict[str, Any] = {}
        if split.is_outer:
            y_train = data.y[split.train_idx]
            metrics = {
                "train_accuracy": _accuracy(y_train, predict_from_states(train_states, fit.params)),
                **_classification_metrics(y_eval, y_pred),
                "final_loss": fit.final_loss,
                "loss_curve": [float(v) for v in fit.loss_history],
                "n_epochs_trained": len(fit.loss_history),
            }
        outcomes[key] = FitOutcome(
            status=fit.status, accuracy=_accuracy(y_eval, y_pred), metrics=metrics
        )
    return outcomes


def evaluate_kernel(
    runs: Sequence[NestedFeatures],
    states: Sequence[States],
    *,
    svm_seed: Callable[[int, int], int],
    compute_alignment: bool = True,
) -> Outcomes:
    """Fit a fidelity-kernel SVM on every (run, split, range) and score it.

    The SVM on a precomputed kernel is deterministic; runs differ through
    their splits.

    Parameters
    ----------
    runs : sequence of NestedFeatures
        Splits and labels of every run.
    states : sequence of States
        Encoded states of every run, from :func:`encode_nested_features`.
    svm_seed : callable
        ``(run, outer_fold) -> random_state`` passed to the SVM.
    compute_alignment : bool, default=True
        Record the kernel-target alignment of each outer training kernel.

    Returns
    -------
    Outcomes
    """
    from sklearn.svm import SVC

    from experiments.kernel import (
        centered_kernel_target_alignment,
        cross_kernel_from_states,
        ensure_psd,
        kernel_matrix_from_states,
        kernel_target_alignment,
    )

    outcomes: Outcomes = {}
    fits = [
        (run, data, index, split, feature_range)
        for run, data in enumerate(runs)
        for index, split in enumerate(data.splits)
        for feature_range in data.ranges
    ]
    for run, data, index, split, feature_range in fits:
        key = (run, index, feature_range)
        y_train = data.y[split.train_idx]
        y_eval = data.y[split.eval_idx]
        try:
            train_states, eval_states = states[run][(index, feature_range)]
            K_train, regularized = ensure_psd(kernel_matrix_from_states(train_states))
            K_eval = cross_kernel_from_states(eval_states, train_states)
            svm = SVC(kernel="precomputed", random_state=svm_seed(run, split.outer_fold))
            svm.fit(K_train, y_train)
            y_pred = svm.predict(K_eval)
        except Exception as exc:  # noqa: BLE001 - recorded per fit, never silenced
            logger.warning(
                "Kernel fit failed in run %d on split %d at %s: %s", run, index, feature_range, exc
            )
            outcomes[key] = FitOutcome(status="failed", error=str(exc))
            continue
        metrics: dict[str, Any] = {"kernel_regularized": bool(regularized)}
        if split.is_outer:
            metrics.update(_classification_metrics(y_eval, y_pred))
        if split.is_outer and compute_alignment:
            # Alignment of the kernel the SVM was trained on: training rows only.
            metrics["kernel_target_alignment"] = float(kernel_target_alignment(K_train, y_train))
            metrics["centered_kernel_target_alignment"] = float(
                centered_kernel_target_alignment(K_train, y_train)
            )
        outcomes[key] = FitOutcome(
            status="success", accuracy=_accuracy(y_eval, y_pred), metrics=metrics
        )
    return outcomes


def evaluate_baseline(
    baseline_name: str,
    runs: Sequence[NestedFeatures],
    *,
    outer_seed: Callable[[int, int], int],
    inner_seed: Callable[[int, int], int],
) -> Outcomes:
    """Fit a classical baseline on every (run, split, range) and score it.

    Classical models see the same splits, the same transforms and the same
    candidate ranges as the quantum ones, so every model selects its input
    scale by the same procedure.

    Parameters
    ----------
    baseline_name : str
        A name accepted by :func:`experiments.classical_baselines.get_classical_baseline`.
    runs : sequence of NestedFeatures
        Splits, labels and preprocessed features of every run.
    outer_seed, inner_seed : callable
        Seeds of outer and inner fits, as in :func:`evaluate_vqc`.

    Returns
    -------
    Outcomes
    """
    from experiments.classical_baselines import run_baseline_single_fold

    outcomes: Outcomes = {}
    for run, data in enumerate(runs):
        for index, split in enumerate(data.splits):
            fold_seed = outer_seed(run, split.outer_fold)
            seed = fold_seed if split.is_outer else inner_seed(fold_seed, int(split.inner_fold))
            y_train = data.y[split.train_idx]
            y_eval = data.y[split.eval_idx]
            for feature_range in data.ranges:
                X_train, X_eval = data.features[(index, feature_range)]
                result = run_baseline_single_fold(
                    baseline_name, X_train, X_eval, y_train, y_eval, seed=seed
                )
                key = (run, index, feature_range)
                if result.get("status") != "success":
                    outcomes[key] = FitOutcome(status="failed", error=result.get("error"))
                    continue
                metrics: dict[str, Any] = {}
                if split.is_outer:
                    metrics = {
                        name: result[name]
                        for name in ("train_accuracy", "precision", "recall", "f1")
                        if name in result
                    }
                outcomes[key] = FitOutcome(
                    status="success", accuracy=float(result["test_accuracy"]), metrics=metrics
                )
    return outcomes


# ---------------------------------------------------------------------------
# Selection and aggregation
# ---------------------------------------------------------------------------

#: Per-range fields kept in a fold's ``by_range`` record, per model family.
_BY_RANGE_FIELDS: tuple[str, ...] = (
    "train_accuracy",
    "final_loss",
    "n_epochs_trained",
    "kernel_regularized",
    "kernel_target_alignment",
    "centered_kernel_target_alignment",
)


def _interval(scores: NDArray[np.float64]) -> tuple[float | None, float | None]:
    """95% interval of a ``(n_runs, n_folds)`` score matrix, ``None`` if undefined."""
    from experiments.statistical import compute_ci_metrics

    metrics = compute_ci_metrics(scores)
    if np.isnan(metrics["ci_lower"]):
        return None, None
    return metrics["ci_lower"], metrics["ci_upper"]


def _std(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def _scored(scores: NDArray[np.float64]) -> list[float]:
    """The entries of a score array that exist (are not NaN), in order."""
    return [float(v) for v in scores[np.isfinite(scores)]]


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def assemble_nested_result(
    runs: Sequence[NestedFeatures],
    outcomes: Outcomes,
    *,
    reference_range: FeatureRange,
    run_metadata: Callable[[int], dict[str, Any]],
    loss_curve: bool = False,
) -> dict[str, Any]:
    """Select each fold's range and aggregate a dataset's results.

    Parameters
    ----------
    runs : sequence of NestedFeatures
        Splits of every run; all runs share the candidate ranges and fold
        counts.
    outcomes : Outcomes
        Every fit, keyed ``(run, split_index, range)``.
    reference_range : FeatureRange
        The range reported separately as ``reference_range_accuracy``.
    run_metadata : callable
        ``run -> dict`` of seeds recorded with each run.
    loss_curve : bool, default=False
        Keep the selected fit's ``loss_curve`` (VQC).

    Returns
    -------
    dict
        The dataset result: ``runs`` with per-fold records, headline metrics
        of the selected models, ``selected_range_counts``,
        ``range_sensitivity`` and ``reference_range_accuracy``.
    """
    # Every run is split the same way (same fold counts, same order), so one
    # index of the splits serves all of them.
    data = runs[0]
    ranges = data.ranges
    keys = {feature_range: range_key(feature_range) for feature_range in ranges}
    outer_index = {s.outer_fold: i for i, s in enumerate(data.splits) if s.is_outer}
    inner_index: dict[int, list[int]] = {}
    for i, s in enumerate(data.splits):
        if not s.is_outer:
            inner_index.setdefault(s.outer_fold, []).append(i)

    records: list[dict[str, Any]] = []
    # Accuracy per (run, outer fold); NaN where there is none.
    nested_acc = np.full((len(runs), len(outer_index)), np.nan)
    collected: dict[str, list[float]] = {
        "train_accuracy": [], "precision": [], "recall": [], "f1": [],
        "kernel_target_alignment": [], "centered_kernel_target_alignment": [],
    }
    by_range_acc = {r: np.full_like(nested_acc, np.nan) for r in ranges}
    # Per-range means of the alignment of each outer training kernel (6b).
    alignment_keys = ("kernel_target_alignment", "centered_kernel_target_alignment")
    by_range_alignment: dict[FeatureRange, dict[str, list[float]]] = {
        r: {k: [] for k in alignment_keys} for r in ranges
    }
    selected_counts: dict[str, int] = {keys[r]: 0 for r in ranges}

    for run in range(len(runs)):
        folds: list[dict[str, Any]] = []
        for column, outer_fold in enumerate(sorted(outer_index)):
            o_index = outer_index[outer_fold]
            record: dict[str, Any] = {"fold": outer_fold}

            inner_scores: dict[FeatureRange, list[float]] = {}
            for feature_range in ranges:
                if len(ranges) == 1:
                    inner_scores[feature_range] = [0.0]  # nothing to select
                    continue
                inner_scores[feature_range] = [
                    float(outcomes[(run, i, feature_range)].accuracy)  # type: ignore[arg-type]
                    for i in inner_index.get(outer_fold, [])
                    if outcomes[(run, i, feature_range)].scored
                ]

            by_range: dict[str, Any] = {}
            for feature_range in ranges:
                outcome = outcomes[(run, o_index, feature_range)]
                entry: dict[str, Any] = {"status": outcome.status}
                if outcome.scored:
                    entry["test_accuracy"] = outcome.accuracy
                    by_range_acc[feature_range][run, column] = outcome.accuracy
                else:
                    entry["error"] = outcome.error
                entry.update({k: outcome.metrics[k] for k in _BY_RANGE_FIELDS if k in outcome.metrics})
                for k in alignment_keys:
                    if outcome.metrics.get(k) is not None:
                        by_range_alignment[feature_range][k].append(float(outcome.metrics[k]))
                by_range[keys[feature_range]] = entry
            record["by_range"] = by_range

            if len(ranges) > 1:
                record["inner_scores"] = {
                    keys[r]: (float(np.mean(v)) if v else None) for r, v in inner_scores.items()
                }
            try:
                selected = select_feature_range(inner_scores)
            except ValueError as exc:
                record.update({"status": "failed", "error": f"no range could be selected: {exc}"})
                folds.append(record)
                continue
            selected_counts[keys[selected]] += 1
            record["selected_range"] = list(selected)

            chosen = outcomes[(run, o_index, selected)]
            record["status"] = chosen.status
            if not chosen.scored:
                record["error"] = chosen.error
                folds.append(record)
                continue
            record["test_accuracy"] = chosen.accuracy
            for name, value in chosen.metrics.items():
                if name == "loss_curve" and not loss_curve:
                    continue
                record[name] = value
                if name in collected and value is not None:
                    collected[name].append(float(value))
            nested_acc[run, column] = chosen.accuracy
            folds.append(record)

        records.append(
            {
                "run": run,
                **run_metadata(run),
                "folds": folds,
                "mean_accuracy": _mean(_scored(nested_acc[run])),
            }
        )

    result: dict[str, Any] = {
        "protocol": {
            "feature_ranges": [list(r) for r in ranges],
            "reference_range": list(reference_range),
            "n_runs": len(runs),
            "n_outer_folds": data.n_outer,
            "n_inner_folds": (
                len(next(iter(inner_index.values()))) if inner_index else 0
            ),
            "selection": SELECTION_RULE if len(ranges) > 1 else "single candidate range",
            "preprocessing": PREPROCESSING_RULE,
            "repetition": REPETITION_RULE,
            "interval": INTERVAL_RULE,
        },
        "runs": records,
        "selected_range_counts": selected_counts,
        "range_sensitivity": {},
        "reference_range_accuracy": None,
    }

    for feature_range in ranges:
        values = _scored(by_range_acc[feature_range])
        low, high = _interval(by_range_acc[feature_range])
        result["range_sensitivity"][keys[feature_range]] = {
            "mean_test_accuracy": _mean(values),
            "std_test_accuracy": _std(values),
            "ci_95_lower": low,
            "ci_95_upper": high,
            "n_observations": len(values),
            **{
                k: _mean(v)
                for k, v in by_range_alignment[feature_range].items()
                if v
            },
        }
    if reference_range in by_range_acc:
        result["reference_range_accuracy"] = _mean(_scored(by_range_acc[reference_range]))

    accuracies = _scored(nested_acc)
    if not accuracies:
        result.update({"status": "failed", "reason": "No successful folds", "mean_test_accuracy": None})
        return result

    low, high = _interval(nested_acc)
    result.update(
        {
            "status": "success",
            "mean_test_accuracy": float(np.mean(accuracies)),
            "std_test_accuracy": _std(accuracies),
            "ci_95_lower": low,
            "ci_95_upper": high,
            "mean_precision": _mean(collected["precision"]),
            "mean_recall": _mean(collected["recall"]),
            "mean_f1": _mean(collected["f1"]),
        }
    )
    if collected["train_accuracy"]:
        result["mean_train_accuracy"] = _mean(collected["train_accuracy"])
        result["std_train_accuracy"] = _std(collected["train_accuracy"])
    if collected["centered_kernel_target_alignment"]:
        result["kernel_target_alignment"] = _mean(collected["kernel_target_alignment"])
        result["centered_kernel_target_alignment"] = _mean(
            collected["centered_kernel_target_alignment"]
        )
    return result
