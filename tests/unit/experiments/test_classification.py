"""The shared nested cross-validation engine of Stages 6a and 6b."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from encoding_atlas import get_encoding
from experiments.classification import (
    FitOutcome,
    NestedFeatures,
    assemble_nested_result,
    build_nested_features,
    encode_nested_features,
    evaluate_baseline,
    evaluate_kernel,
    evaluate_vqc,
)
from experiments.datasets import load_raw_dataset
from experiments.nested_cv import REFERENCE_RANGE, Split, range_key

PI = math.pi
R1, R2, R3 = (0.0, PI / 2), (0.0, PI), REFERENCE_RANGE
RANGES = (R1, R2, R3)


def _toy_features(n_outer: int = 2, n_inner: int = 2) -> NestedFeatures:
    """Index-only splits: outer fold o has inner folds 0..n_inner-1."""
    splits: list[Split] = []
    idx = np.arange(4)
    for o in range(n_outer):
        splits.append(Split(o, None, idx, idx))
        splits.extend(Split(o, i, idx, idx) for i in range(n_inner))
    return NestedFeatures(
        y=np.zeros(4, dtype=np.intp), splits=splits, ranges=RANGES, features={}
    )


def _outcomes(
    data: NestedFeatures,
    inner: dict[tuple[float, float], list[float]],
    outer: dict[tuple[float, float], float],
    runs: int = 1,
) -> dict:
    """Same inner scores in every outer fold; outer accuracy per range."""
    out = {}
    for run in range(runs):
        for index, split in enumerate(data.splits):
            for r in data.ranges:
                if split.is_outer:
                    out[(run, index, r)] = FitOutcome(
                        "success", outer[r], {"train_accuracy": 0.9, "precision": 0.5}
                    )
                else:
                    out[(run, index, r)] = FitOutcome(
                        "success", inner[r][int(split.inner_fold)]
                    )
    return out


def _assemble(data, outcomes, n_runs=1, **kwargs):
    defaults = dict(
        reference_range=REFERENCE_RANGE,
        run_metadata=lambda run: {"seed": run},
    )
    defaults.update(kwargs)
    return assemble_nested_result([data] * n_runs, outcomes, **defaults)


class TestAssemble:
    def test_selection_reports_the_outer_model_at_the_selected_range(self) -> None:
        data = _toy_features()
        result = _assemble(
            data,
            _outcomes(
                data,
                {R1: [0.9, 0.7], R2: [0.6, 0.6], R3: [0.5, 0.5]},
                {R1: 0.55, R2: 0.95, R3: 0.65},
            ),
        )
        assert result["status"] == "success"
        for fold in result["runs"][0]["folds"]:
            assert fold["selected_range"] == list(R1)
            assert fold["test_accuracy"] == 0.55  # not the best outer range (R2)
            assert fold["inner_scores"][range_key(R1)] == pytest.approx(0.8)
            assert set(fold["by_range"]) == {range_key(r) for r in RANGES}
            assert fold["by_range"][range_key(R2)]["test_accuracy"] == 0.95
        assert result["mean_test_accuracy"] == pytest.approx(0.55)
        assert result["selected_range_counts"] == {
            range_key(R1): 2,
            range_key(R2): 0,
            range_key(R3): 0,
        }
        assert result["range_sensitivity"][range_key(R2)][
            "mean_test_accuracy"
        ] == pytest.approx(0.95)
        assert result["reference_range_accuracy"] == pytest.approx(0.65)
        assert result["mean_train_accuracy"] == pytest.approx(0.9)
        assert result["mean_precision"] == pytest.approx(0.5)
        assert result["protocol"]["n_outer_folds"] == 2
        assert result["protocol"]["n_inner_folds"] == 2
        assert result["runs"][0]["seed"] == 0

    def test_tie_goes_to_the_wider_range(self) -> None:
        data = _toy_features()
        result = _assemble(
            data,
            _outcomes(
                data,
                {R1: [0.8, 0.8], R2: [0.8, 0.8], R3: [0.2, 0.2]},
                {R1: 0.1, R2: 0.2, R3: 0.3},
            ),
        )
        assert all(f["selected_range"] == list(R2) for f in result["runs"][0]["folds"])

    def test_failed_inner_fits_do_not_score(self) -> None:
        data = _toy_features()
        outcomes = _outcomes(
            data,
            {R1: [0.9, 0.9], R2: [0.1, 0.1], R3: [0.1, 0.1]},
            {R1: 0.4, R2: 0.5, R3: 0.6},
        )
        for key in outcomes:
            if key[2] == R1 and not data.splits[key[1]].is_outer:
                outcomes[key] = FitOutcome("failed", error="boom")
        result = _assemble(data, outcomes)
        assert all(f["selected_range"] == list(R3) for f in result["runs"][0]["folds"])
        assert all(
            f["inner_scores"][range_key(R1)] is None for f in result["runs"][0]["folds"]
        )

    def test_failed_selected_outer_fit_fails_the_fold(self) -> None:
        data = _toy_features()
        outcomes = _outcomes(
            data,
            {R1: [0.9, 0.9], R2: [0.1, 0.1], R3: [0.1, 0.1]},
            {R1: 0.4, R2: 0.5, R3: 0.6},
        )
        outcomes[(0, 0, R1)] = FitOutcome("failed", error="boom")  # outer fold 0 at R1
        result = _assemble(data, outcomes)
        fold0, fold1 = result["runs"][0]["folds"]
        assert fold0["status"] == "failed" and "test_accuracy" not in fold0
        assert fold0["by_range"][range_key(R1)] == {"status": "failed", "error": "boom"}
        assert fold1["test_accuracy"] == 0.4
        assert result["mean_test_accuracy"] == pytest.approx(0.4)
        assert result["range_sensitivity"][range_key(R1)]["n_observations"] == 1

    def test_no_successful_fold(self) -> None:
        data = _toy_features()
        outcomes = {
            k: FitOutcome("failed", error="x")
            for k in _outcomes(
                data, {r: [0, 0] for r in RANGES}, dict.fromkeys(RANGES, 0)
            )
        }
        result = _assemble(data, outcomes)
        assert result["status"] == "failed"
        assert result["mean_test_accuracy"] is None

    def test_diverged_fits_are_scored(self) -> None:
        data = _toy_features()
        outcomes = _outcomes(
            data,
            {R1: [0.9, 0.9], R2: [0.1, 0.1], R3: [0.1, 0.1]},
            {R1: 0.4, R2: 0.5, R3: 0.6},
        )
        outcomes[(0, 0, R1)] = FitOutcome("diverged", 0.3)
        result = _assemble(data, outcomes)
        assert result["runs"][0]["folds"][0]["status"] == "diverged"
        assert result["runs"][0]["folds"][0]["test_accuracy"] == 0.3

    def test_interval_is_corrected_for_overlapping_training_sets(self) -> None:
        """The interval is that of the (runs, folds) scores, not of n scores."""
        from encoding_atlas.benchmark import corrected_resampled_ci

        data = _toy_features()
        outcomes = _outcomes(
            data,
            {R1: [0.9, 0.9], R2: [0.1, 0.1], R3: [0.1, 0.1]},
            {R1: 0.4, R2: 0.5, R3: 0.6},
            runs=3,
        )
        accuracies = [0.4, 0.5, 0.45, 0.55, 0.35, 0.5]
        outer = [i for i, s in enumerate(data.splits) if s.is_outer]
        for run in range(3):
            for column, index in enumerate(outer):
                value = accuracies[2 * run + column]
                outcomes[(run, index, R1)] = FitOutcome("success", value)
        result = _assemble(data, outcomes, n_runs=3)
        low, high = corrected_resampled_ci(accuracies, n_folds=2)
        assert result["mean_test_accuracy"] == pytest.approx(np.mean(accuracies))
        assert result["std_test_accuracy"] == pytest.approx(np.std(accuracies, ddof=1))
        assert result["ci_95_lower"] == pytest.approx(max(low, 0.0))
        assert result["ci_95_upper"] == pytest.approx(min(high, 1.0))
        assert result["range_sensitivity"][range_key(R1)][
            "ci_95_lower"
        ] == pytest.approx(max(low, 0.0))
        assert result["protocol"]["n_runs"] == 3
        assert [r["mean_accuracy"] for r in result["runs"]] == pytest.approx(
            [0.45, 0.5, 0.425]
        )

    def test_one_score_has_no_interval(self) -> None:
        data = _toy_features(n_outer=2)
        outcomes = _outcomes(
            data,
            {R1: [0.9, 0.9], R2: [0.1, 0.1], R3: [0.1, 0.1]},
            {R1: 0.4, R2: 0.5, R3: 0.6},
        )
        outcomes[(0, 0, R1)] = FitOutcome("failed", error="boom")
        result = _assemble(data, outcomes)
        assert result["mean_test_accuracy"] == 0.4
        assert result["ci_95_lower"] is None and result["ci_95_upper"] is None
        assert result["std_test_accuracy"] is None

    def test_runs_select_independently(self) -> None:
        data = _toy_features()
        outcomes = _outcomes(
            data,
            {R1: [0.9, 0.9], R2: [0.1, 0.1], R3: [0.1, 0.1]},
            {R1: 0.4, R2: 0.5, R3: 0.6},
            runs=2,
        )
        for run, index, r in list(outcomes):
            if run == 1 and not data.splits[index].is_outer:
                outcomes[(run, index, r)] = FitOutcome(
                    "success", 1.0 if r == R3 else 0.0
                )
        result = _assemble(data, outcomes, n_runs=2)
        assert {f["selected_range"][1] for f in result["runs"][0]["folds"]} == {R1[1]}
        assert {f["selected_range"][1] for f in result["runs"][1]["folds"]} == {R3[1]}
        assert result["mean_test_accuracy"] == pytest.approx(0.5)

    def test_loss_curve_kept_only_when_asked(self) -> None:
        data = _toy_features()
        outcomes = _outcomes(
            data,
            {R1: [0.9, 0.9], R2: [0.1, 0.1], R3: [0.1, 0.1]},
            {R1: 0.4, R2: 0.5, R3: 0.6},
        )
        for key, outcome in outcomes.items():
            if data.splits[key[1]].is_outer:
                outcome.metrics["loss_curve"] = [1.0, 0.5]
        assert "loss_curve" not in _assemble(data, outcomes)["runs"][0]["folds"][0]
        assert _assemble(data, outcomes, loss_curve=True)["runs"][0]["folds"][0][
            "loss_curve"
        ] == [1.0, 0.5]


class TestBuildFeatures:
    def test_single_range_has_no_inner_splits(self) -> None:
        X, y = load_raw_dataset("moons", seed=42, max_samples=40)
        data = build_nested_features(
            "moons",
            X,
            y,
            ranges=(R3,),
            n_outer=3,
            outer_seed=42,
            n_inner=2,
            inner_seed=lambda o: o,
        )
        assert all(s.is_outer for s in data.splits)
        assert set(data.features) == {(i, R3) for i in range(3)}

    def test_every_split_and_range_is_preprocessed(self) -> None:
        X, y = load_raw_dataset("wine")
        data = build_nested_features(
            "wine",
            X,
            y,
            ranges=RANGES,
            n_outer=3,
            outer_seed=42,
            n_inner=2,
            inner_seed=lambda o: o,
        )
        assert data.n_outer == 3
        assert len(data.splits) == 3 * 3
        for index, split in enumerate(data.splits):
            for r in RANGES:
                train, evaluation = data.features[(index, r)]
                assert train.shape == (split.train_idx.size, 4)
                assert evaluation.shape == (split.eval_idx.size, 4)
                assert_allclose(train.max(axis=0), r[1], atol=1e-12)


def _kernel_data(y_override=None, X_override=None, outer_seed=42):
    X, y = load_raw_dataset("moons", seed=42, max_samples=60)
    if X_override is not None:
        X = X_override(X, y)
    if y_override is not None:
        y = y_override(y)
    data = build_nested_features(
        "moons",
        X,
        y,
        ranges=RANGES,
        n_outer=3,
        outer_seed=outer_seed,
        n_inner=2,
        inner_seed=lambda o: 7 + o,
    )
    return data


class TestEncodeFeatures:
    def test_states_match_a_direct_simulation_of_every_split(self) -> None:
        """Simulating each distinct row once changes no state of any split."""
        from encoding_atlas.analysis._utils import simulate_encoding_statevectors_batch

        encoding = get_encoding("iqp", n_features=2, reps=1)
        runs = [_kernel_data(), _kernel_data(outer_seed=43)]
        states = encode_nested_features(encoding, runs, "pennylane")
        assert len(states) == 2
        for data, run_states in zip(runs, states):
            assert run_states.keys() == data.features.keys()
            for key, pair in data.features.items():
                for X, simulated in zip(pair, run_states[key]):
                    expected = simulate_encoding_statevectors_batch(encoding, X)
                    np.testing.assert_array_equal(simulated, expected)

    def test_each_distinct_row_is_simulated_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import encoding_atlas.analysis._utils as utils

        batches: list[np.ndarray] = []
        real = utils.simulate_encoding_statevectors_batch

        def spy(encoding, X, backend="pennylane"):
            batches.append(np.asarray(X))
            return real(encoding, X, backend=backend)

        monkeypatch.setattr(utils, "simulate_encoding_statevectors_batch", spy)
        data = _kernel_data()
        encode_nested_features(
            get_encoding("angle", n_features=2), [data, data], "pennylane"
        )
        assert len(batches) == 1
        assert len(np.unique(batches[0], axis=0)) == len(batches[0])
        assert len(batches[0]) < sum(len(X) for f in data.features.values() for X in f)


class TestKernelEvaluator:
    def test_matches_the_per_entry_kernel_functions(self) -> None:
        from sklearn.svm import SVC

        from experiments.kernel import (
            compute_kernel_matrix,
            compute_kernel_matrix_cross,
            ensure_psd,
        )

        encoding = get_encoding("iqp", n_features=2, reps=1)
        data = _kernel_data()
        outcomes = evaluate_kernel(
            [data],
            encode_nested_features(encoding, [data], "pennylane"),
            svm_seed=lambda run, f: f,
        )
        for index, split in enumerate(data.splits):
            for r in RANGES:
                X_train, X_eval = data.features[(index, r)]
                K, states = compute_kernel_matrix(encoding, X_train, return_states=True)
                K_psd, _ = ensure_psd(K)
                K_eval = compute_kernel_matrix_cross(
                    encoding, X_train, X_eval, train_states=states
                )
                y_pred = (
                    SVC(kernel="precomputed")
                    .fit(K_psd, data.y[split.train_idx])
                    .predict(K_eval)
                )
                expected = float(np.mean(y_pred == data.y[split.eval_idx]))
                assert outcomes[(0, index, r)].accuracy == pytest.approx(expected)

    def test_alignment_uses_training_rows_only(self) -> None:
        encoding = get_encoding("angle", n_features=2)
        data = _kernel_data()
        outcomes = evaluate_kernel(
            [data],
            encode_nested_features(encoding, [data], "pennylane"),
            svm_seed=lambda run, f: f,
        )
        flipped = _kernel_data()
        for split in flipped.splits:
            if split.is_outer:
                flipped.y[split.eval_idx] = 1 - flipped.y[split.eval_idx]
                break
        # Outer fold 0's training rows are unchanged, so its alignment is too.
        out_flipped = evaluate_kernel(
            [flipped],
            encode_nested_features(encoding, [flipped], "pennylane"),
            svm_seed=lambda run, f: f,
        )
        for r in RANGES:
            assert out_flipped[(0, 0, r)].metrics[
                "centered_kernel_target_alignment"
            ] == pytest.approx(
                outcomes[(0, 0, r)].metrics["centered_kernel_target_alignment"]
            )

    def test_runs_with_their_own_split_are_repetitions(self) -> None:
        """The SVM is deterministic: runs vary only because their splits do."""
        encoding = get_encoding("angle", n_features=2)
        rng = np.random.default_rng(0)

        def noisy(y):
            return np.where(rng.random(y.size) < 0.25, 1 - y, y)

        labels = noisy(_kernel_data().y)
        runs = [_kernel_data(lambda y: labels, outer_seed=s) for s in (42, 42, 43, 44)]
        outcomes = evaluate_kernel(
            runs,
            encode_nested_features(encoding, runs, "pennylane"),
            svm_seed=lambda run, f: run + f,
        )
        scores = [
            [
                outcomes[(run, i, R2)].accuracy
                for i, split in enumerate(data.splits)
                if split.is_outer
            ]
            for run, data in enumerate(runs)
        ]
        assert scores[0] == scores[1]  # same split: a copy, not a repetition
        assert len({tuple(s) for s in scores[1:]}) > 1

    def test_alignment_can_be_disabled(self) -> None:
        encoding = get_encoding("angle", n_features=2)
        data = _kernel_data()
        outcomes = evaluate_kernel(
            [data],
            encode_nested_features(encoding, [data], "pennylane"),
            svm_seed=lambda run, f: f,
            compute_alignment=False,
        )
        assert all(
            "kernel_target_alignment" not in o.metrics for o in outcomes.values()
        )


class TestNoLeakage:
    """Selection uses inner folds only: corrupting the outer test rows —
    features and labels — cannot change a single selected range."""

    @staticmethod
    def _corrupt_outer_test(fold: int):
        def corrupt_X(X, y):
            data = build_nested_features(
                "moons",
                X,
                y,
                ranges=RANGES,
                n_outer=3,
                outer_seed=42,
                n_inner=2,
                inner_seed=lambda o: 7 + o,
            )
            test = next(
                s for s in data.splits if s.is_outer and s.outer_fold == fold
            ).eval_idx
            X = X.copy()
            X[test] = np.random.default_rng(1).normal(size=(test.size, X.shape[1])) * 50
            return X

        return corrupt_X

    def test_kernel_selection_ignores_outer_test_rows(self) -> None:
        encoding = get_encoding("iqp", n_features=2, reps=1)
        clean = _kernel_data()
        dirty = _kernel_data(X_override=self._corrupt_outer_test(1))
        test_rows = next(
            s for s in dirty.splits if s.is_outer and s.outer_fold == 1
        ).eval_idx
        dirty.y[test_rows] = 1 - dirty.y[test_rows]

        def selections(data):
            outcomes = evaluate_kernel(
                [data],
                encode_nested_features(encoding, [data], "pennylane"),
                svm_seed=lambda run, f: f,
            )
            result = _assemble(data, outcomes)
            return result["runs"][0]["folds"]

        clean_folds, dirty_folds = selections(clean), selections(dirty)
        assert clean_folds[1]["selected_range"] == dirty_folds[1]["selected_range"]
        assert clean_folds[1]["inner_scores"] == dirty_folds[1]["inner_scores"]

    def test_vqc_selection_ignores_outer_test_rows(self) -> None:
        encoding = get_encoding("angle", n_features=2)
        clean = _kernel_data()
        dirty = _kernel_data(X_override=self._corrupt_outer_test(0))
        test_rows = next(
            s for s in dirty.splits if s.is_outer and s.outer_fold == 0
        ).eval_idx
        dirty.y[test_rows] = 1 - dirty.y[test_rows]

        def folds(data):
            outcomes = evaluate_vqc(
                [data],
                encode_nested_features(encoding, [data], "pennylane"),
                outer_seed=lambda run, fold: 100 + fold,
                inner_seed=lambda seed, inner: seed + 7 * (inner + 1),
                n_var_layers=2,
                lr=0.05,
                epochs=3,
            )
            return _assemble(data, outcomes)["runs"][0]["folds"]

        clean_folds, dirty_folds = folds(clean), folds(dirty)
        assert clean_folds[0]["selected_range"] == dirty_folds[0]["selected_range"]
        assert clean_folds[0]["inner_scores"] == dirty_folds[0]["inner_scores"]


class TestEvaluators:
    def test_vqc_outer_fits_match_one_classifier_per_fit(self) -> None:
        """An outer fit equals a VQCClassifier trained on the same features
        with the same seed."""
        from experiments.vqc import VQCClassifier

        encoding = get_encoding("angle", n_features=2)
        data = _kernel_data()
        outcomes = evaluate_vqc(
            [data],
            encode_nested_features(encoding, [data], "pennylane"),
            outer_seed=lambda run, fold: 500 + fold,
            inner_seed=lambda seed, inner: seed + 1,
            n_var_layers=2,
            lr=0.05,
            epochs=2,
        )
        index = next(i for i, s in enumerate(data.splits) if s.is_outer)
        split = data.splits[index]
        X_train, X_eval = data.features[(index, R2)]
        reference = VQCClassifier(encoding, n_var_layers=2, lr=0.05, epochs=2, seed=500)
        reference.fit(X_train, data.y[split.train_idx])
        expected = float(np.mean(reference.predict(X_eval) == data.y[split.eval_idx]))
        assert outcomes[(0, index, R2)].accuracy == pytest.approx(expected)
        assert outcomes[(0, index, R2)].metrics["n_epochs_trained"] == 2

    def test_seeds_depend_on_run_and_split_but_not_on_range(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Candidate ranges are compared from identical initial angles."""
        import experiments.vqc as vqc_module

        captured: list = []
        real = vqc_module.train_vqc_batch

        def spy(jobs, **kwargs):
            captured.extend(jobs)
            return real(jobs, **kwargs)

        monkeypatch.setattr(vqc_module, "train_vqc_batch", spy)
        encoding = get_encoding("angle", n_features=2)
        data = _kernel_data()
        evaluate_vqc(
            [data, data],
            encode_nested_features(encoding, [data, data], "pennylane"),
            outer_seed=lambda run, fold: 1000 * run + fold,
            inner_seed=lambda seed, inner: seed + 100 * (inner + 1),
            n_var_layers=1,
            lr=0.01,
            epochs=1,
        )
        per_split = len(RANGES)
        assert len(captured) == 2 * len(data.splits) * per_split
        groups = [
            captured[k : k + per_split] for k in range(0, len(captured), per_split)
        ]
        assert all(len({job.seed for job in group}) == 1 for group in groups)
        seeds = [group[0].seed for group in groups]
        assert len(set(seeds)) == len(seeds)  # distinct per (run, split)

    def test_baseline(self) -> None:
        data = _kernel_data()
        outcomes = evaluate_baseline(
            "svm_rbf",
            [data, data],
            outer_seed=lambda run, fold: run,
            inner_seed=lambda s, i: s + i,
        )
        assert len(outcomes) == 2 * len(data.splits) * len(RANGES)
        outer = [o for (run, i, r), o in outcomes.items() if data.splits[i].is_outer]
        assert all(o.status == "success" and 0 <= o.accuracy <= 1 for o in outer)
        assert all(
            {"train_accuracy", "precision", "recall", "f1"} <= set(o.metrics)
            for o in outer
        )


class TestStage6aLayers:
    """Stage 6a trains, and records, one variational layer per qubit."""

    @pytest.mark.parametrize(
        ("name", "params", "vqc_params", "layers"),
        [
            ("angle", {"n_features": 2}, {"n_var_layers": None}, 2),
            ("angle", {"n_features": 4}, {"n_var_layers": None}, 4),
            ("angle", {"n_features": 4}, {}, 4),
            ("angle", {"n_features": 4}, {"n_var_layers": 1}, 1),
            # Layers follow qubits: 4 features on 2, and 2 features on 3.
            ("amplitude", {"n_features": 4}, {"n_var_layers": None}, 2),
            (
                "so2_equivariant",
                {"n_features": 2, "max_angular_momentum": 2},
                {"n_var_layers": None},
                3,
            ),
        ],
    )
    def test_layers_reach_the_trainer_and_the_result(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        params: dict,
        vqc_params: dict,
        layers: int,
    ) -> None:
        import experiments.vqc as vqc_module
        from experiments.config import ExperimentConfig
        from experiments.runner import _handle_vqc

        trained: list[tuple[int, ...]] = []
        real = vqc_module.train_vqc_batch

        def spy(jobs, **kwargs):
            fits = real(jobs, **kwargs)
            trained.extend(fit.params.shape for fit in fits)
            return fits

        monkeypatch.setattr(vqc_module, "train_vqc_batch", spy)
        config = ExperimentConfig(
            stage="vqc",
            base_seed=42,
            backend="pennylane",
            encoding_specs=[],
            analysis_params={
                "datasets": ["moons", "iris"],
                "n_runs": 1,
                "n_folds": 2,
                "max_samples": 16,
                "feature_ranges": [[0.0, PI]],
                "vqc_params": {**vqc_params, "lr": 0.05, "epochs": 1},
            },
            output_dir="unused",
        )
        encoding = get_encoding(name, **params)
        result = _handle_vqc(encoding, config, config.stage_seed)
        assert result["n_var_layers"] == layers
        assert trained == [(layers, encoding.n_qubits)] * 2
        dataset = "moons" if encoding.n_features == 2 else "iris"
        assert result["datasets"][dataset]["status"] == "success"
