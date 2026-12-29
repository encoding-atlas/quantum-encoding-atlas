"""Inference from the repeated cross-validation of Stages 6a and 6b.

Every run repeats the cross-validation with its own split, shared by all
encodings and baselines. The pipeline keeps scores as (runs, folds) matrices
so that a failed fold cannot shift the pairing, and derives every interval and
test from the library's corrected resampled statistics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from encoding_atlas.benchmark import (
    corrected_resampled_ci,
    corrected_resampled_ttest,
    corrected_standard_error,
)
from experiments.datasets import load_raw_dataset
from experiments.nested_cv import nested_splits
from experiments.statistical import (
    compare_cv_groups,
    compare_cv_scores,
    compare_to_baselines,
    compute_ci_metrics,
    cv_score_matrix,
    finite_scores,
    holm_bonferroni_correction,
    pairwise_comparisons,
    suite_mean_ci,
)

NAN = float("nan")


def _scores(mean: float, seed: int, runs: int = 10, spread: float = 0.03) -> np.ndarray:
    return np.random.default_rng(seed).normal(mean, spread, (runs, 5)).clip(0, 1)


def _dataset_result(matrix: Any, seeds: list[int] | None = None) -> dict[str, Any]:
    """A Stage 6 dataset result holding ``matrix`` (NaN = failed fold)."""
    matrix = np.asarray(matrix, dtype=float)
    seeds = seeds or [42 + 100_000 * r for r in range(len(matrix))]
    ci = compute_ci_metrics(matrix)
    return {
        "status": "success",
        "mean_test_accuracy": ci["mean"],
        "ci_95_lower": ci["ci_lower"],
        "ci_95_upper": ci["ci_upper"],
        "runs": [
            {
                "run": r,
                "cv_fold_seed": seeds[r],
                "folds": [
                    (
                        {"fold": f, "status": "failed", "error": "x"}
                        if np.isnan(v)
                        else {"fold": f, "status": "success", "test_accuracy": float(v)}
                    )
                    for f, v in enumerate(row)
                ],
            }
            for r, row in enumerate(matrix)
        ],
    }


class TestScoreMatrix:
    def test_failed_folds_keep_their_place(self) -> None:
        matrix = [[0.9, NAN, 0.7], [0.8, 0.6, 0.5]]
        np.testing.assert_array_equal(cv_score_matrix(_dataset_result(matrix)), matrix)
        assert finite_scores(matrix).tolist() == [0.9, 0.7, 0.8, 0.6, 0.5]

    def test_diverged_fits_are_scored(self) -> None:
        result = _dataset_result([[0.9, 0.8]])
        result["runs"][0]["folds"][0]["status"] = "diverged"
        assert cv_score_matrix(result).tolist() == [[0.9, 0.8]]

    def test_results_that_repeat_one_split_are_rejected(self) -> None:
        """What every result looked like before runs had their own split."""
        result = _dataset_result([[0.9, 0.8], [0.9, 0.8]], seeds=[42, 42])
        with pytest.raises(ValueError, match="regenerate Stage 6"):
            cv_score_matrix(result)

    def test_no_runs(self) -> None:
        assert cv_score_matrix({}).size == 0

    @pytest.mark.parametrize(
        "function",
        [finite_scores, compute_ci_metrics, lambda s: compare_cv_scores(s, s)],
    )
    def test_flat_score_lists_are_rejected(self, function: Any) -> None:
        """A flat list has lost the fold count the correction needs."""
        with pytest.raises(ValueError, match="n_runs, n_folds"):
            function([0.8, 0.9, 0.7])


class TestIntervals:
    def test_dataset_interval_is_the_library_interval(self) -> None:
        scores = _scores(0.8, 0)
        metrics = compute_ci_metrics(scores)
        low, high = corrected_resampled_ci(scores.ravel().tolist(), n_folds=5)
        assert (metrics["ci_lower"], metrics["ci_upper"]) == pytest.approx((low, high))
        assert metrics["mean"] == pytest.approx(scores.mean())
        assert metrics["std"] == pytest.approx(scores.std(ddof=1))

    def test_accuracy_bounds(self) -> None:
        metrics = compute_ci_metrics([[1.0, 1.0, 0.9]])
        assert metrics["ci_upper"] == 1.0
        metrics = compute_ci_metrics([[0.0, 0.0, 0.1]])
        assert metrics["ci_lower"] == 0.0

    def test_too_few_scores(self) -> None:
        single = compute_ci_metrics([[0.8, NAN]])
        assert single["mean"] == 0.8
        assert all(math.isnan(single[k]) for k in ("std", "ci_lower", "ci_upper"))
        assert all(math.isnan(v) for v in compute_ci_metrics([[NAN, NAN]]).values())

    def test_suite_interval_of_one_dataset_is_its_own_interval(self) -> None:
        scores = _scores(0.8, 1)
        metrics = compute_ci_metrics(scores)
        assert suite_mean_ci([scores]) == pytest.approx(
            (metrics["ci_lower"], metrics["ci_upper"])
        )

    def test_suite_interval_formula(self) -> None:
        from scipy import stats

        a, b = _scores(0.8, 2, spread=0.05), _scores(0.6, 3, runs=4)
        variances = [
            corrected_standard_error(m.ravel().tolist(), n_folds=5) ** 2 for m in (a, b)
        ]
        dof = sum(variances) ** 2 / (variances[0] ** 2 / 49 + variances[1] ** 2 / 19)
        half = stats.t.ppf(0.975, dof) * math.sqrt(sum(variances)) / 2
        centre = (a.mean() + b.mean()) / 2  # datasets weigh equally, not scores
        assert suite_mean_ci([a, b]) == pytest.approx((centre - half, centre + half))

    def test_suite_interval_edge_cases(self) -> None:
        assert suite_mean_ci([np.full((2, 5), 0.5)]) == (0.5, 0.5)
        assert np.isnan(suite_mean_ci([])).all()
        assert np.isnan(suite_mean_ci([_scores(0.8, 0), [[0.7, NAN]]])).all()


class TestComparisons:
    def test_pairs_are_tested_on_shared_folds(self) -> None:
        a, b = _scores(0.8, 0), _scores(0.78, 1)
        a[0, 1], b[3, 4] = NAN, NAN
        shared = np.isfinite(a) & np.isfinite(b)
        result = compare_cv_scores(a, b)
        assert result["n_pairs"] == 48
        assert (
            result["p_value"]
            == corrected_resampled_ttest(
                a[shared].tolist(), b[shared].tolist(), n_folds=5
            )[1]
        )

    def test_shapes_must_match(self) -> None:
        with pytest.raises(ValueError, match="equal shapes"):
            compare_cv_scores(np.zeros((2, 5)), np.zeros((3, 5)))

    def test_without_two_shared_folds_nothing_is_claimed(self) -> None:
        result = compare_cv_scores([[0.9, NAN]], [[NAN, 0.1]])
        assert (result["p_value"], result["n_pairs"]) == (1.0, 0)

    def test_pairwise(self) -> None:
        scores = {"a": _scores(0.9, 0), "b": _scores(0.6, 1), "c": _scores(0.6, 2)}
        result = pairwise_comparisons(scores)
        assert result["n_comparisons"] == 3
        by_pair = {(p["method_a"], p["method_b"]): p for p in result["pairs"]}
        assert by_pair[("a", "b")]["significant"]
        assert by_pair[("a", "c")]["significant"]
        assert not by_pair[("b", "c")]["significant"]
        assert result["n_significant"] == 2
        assert by_pair[("a", "b")]["cliffs_delta"] == 1.0

    def test_group_members_are_not_observations(self) -> None:
        """Listing a method twice adds no evidence; pooling its folds would."""
        a, b = _scores(0.80, 0), _scores(0.79, 1)
        once = compare_cv_groups([a], [b])
        assert compare_cv_groups([a, a, a], [b, b]) == pytest.approx(once)
        assert once["p_value"] == compare_cv_scores(a, b)["p_value"]
        assert once["mean_a"] == pytest.approx(a.mean())

    def test_group_fold_needs_every_method(self) -> None:
        a, b = _scores(0.8, 0), _scores(0.7, 1)
        a[2, 2] = NAN
        assert compare_cv_groups([a, _scores(0.8, 3)], [b])["n_pairs"] == 49
        with pytest.raises(ValueError, match="at least one method"):
            compare_cv_groups([], [b])

    def test_baseline_family_covers_every_method(self) -> None:
        """Holm runs over methods x baselines, not over the baselines alone."""
        methods = {f"m{i}": _scores(0.80 + 0.002 * i, i) for i in range(12)}
        baselines = {"x": _scores(0.77, 50), "y": _scores(0.60, 51)}
        records = compare_to_baselines(methods, baselines)
        assert len(records) == 24
        p_values = [r["p_value"] for r in records.values()]
        assert [
            r["significant"] for r in records.values()
        ] == holm_bonferroni_correction(p_values)


def _profile(scores: dict[str, np.ndarray], **extra: Any) -> dict[str, Any]:
    return {
        "vqc_folds": scores,
        "vqc_accuracy": {ds: float(np.nanmean(m)) for ds, m in scores.items()},
        **extra,
    }


class TestStage7:
    def test_h2_compares_one_value_per_fold_and_group(self) -> None:
        from experiments.tradeoff import analyze_equivariant_vs_general

        profiles = {
            "swap_equivariant": _profile({"xor": _scores(0.9, 0)}, is_equivariant=True),
            "cyclic_equivariant": _profile(
                {"xor": _scores(0.9, 1)}, is_equivariant=True
            ),
            "angle": _profile({"xor": _scores(0.7, 2)}),
            "iqp": _profile({"xor": _scores(0.7, 3)}),
        }
        result = analyze_equivariant_vs_general(profiles)
        xor = result["symmetric_datasets"]["xor"]
        equivariant = (_scores(0.9, 0) + _scores(0.9, 1)) / 2
        general = (_scores(0.7, 2) + _scores(0.7, 3)) / 2
        assert xor["n_pairs"] == 50  # not 100 pooled scores per group
        assert (
            xor["p_value"]
            == corrected_resampled_ttest(
                equivariant.ravel().tolist(), general.ravel().tolist(), n_folds=5
            )[1]
        )
        assert xor["mean_difference"] == pytest.approx(
            equivariant.mean() - general.mean()
        )
        assert (xor["n_equivariant"], xor["n_general"]) == (2, 2)
        assert xor["significant"]
        assert result["h2_verdict"]["verdict"] == "supported"

    def test_h2_uses_the_matching_symmetry_only(self) -> None:
        """On circles only SO(2) counts as equivariant."""
        from experiments.tradeoff import analyze_equivariant_vs_general

        profiles = {
            "so2_equivariant": _profile(
                {"circles": _scores(0.6, 0)}, is_equivariant=True
            ),
            "swap_equivariant": _profile(
                {"circles": _scores(0.9, 1)}, is_equivariant=True
            ),
            "angle": _profile({"circles": _scores(0.9, 2)}),
        }
        result = analyze_equivariant_vs_general(profiles)
        circles = result["symmetric_datasets"]["circles"]
        assert (circles["n_equivariant"], circles["n_general"]) == (1, 2)
        assert circles["mean_difference"] < 0
        assert result["h2_verdict"]["verdict"] == "refuted"

    def test_h2_without_a_group(self) -> None:
        from experiments.tradeoff import analyze_equivariant_vs_general

        result = analyze_equivariant_vs_general(
            {"angle": _profile({"xor": _scores(0.7, 2)})}
        )
        assert result["symmetric_datasets"]["xor"]["status"] == "insufficient_data"
        assert result["h2_verdict"]["verdict"] == "inconclusive"

    @pytest.mark.parametrize(
        ("differences", "verdict", "finding"),
        [
            ([1, 2, 3, 4, 5, 6, 7, 8], "supported", "higher expressibility in 8/8"),
            # Significant, but against re-uploading (p = 0.039 and 0.027).
            (
                [1, 2, -3, -4, -5, -6, -7, -8],
                "inconclusive",
                "single-pass encodings are significantly more expressible",
            ),
            (
                [1, 2, 3, -4, -5, -6, -7, -8, -9, -10],
                "inconclusive",
                "single-pass encodings are significantly more expressible",
            ),
            (
                [1, 2, 3, 4, -5, -6, -7, -8],
                "inconclusive",
                "not statistically significant",
            ),
            ([1, -2, -3, -4, -5, -6, -7, -8], "refuted", "in 7/8 pairs"),
        ],
    )
    def test_h3_reads_the_direction_of_its_test(
        self,
        monkeypatch: pytest.MonkeyPatch,
        differences: list[float],
        verdict: str,
        finding: str,
    ) -> None:
        from experiments import tradeoff

        monkeypatch.setattr(
            tradeoff,
            "_MATCHED_PAIRS",
            [
                ("data_reuploading", {"pair": k}, "iqp", {"pair": k})
                for k in range(len(differences) // 2)
            ],
        )
        records = [
            {
                "encoding_name": name,
                "encoding_params": {"n_features": 2 + 2 * (i % 2), "pair": i // 2},
                "result": {"expressibility": value},
            }
            for i, difference in enumerate(differences)
            for name, value in (
                ("data_reuploading", 0.5 + 0.01 * difference),
                ("iqp", 0.5),
            )
        ]
        result = tradeoff.analyze_data_reuploading_advantage({}, records)
        assert len(result["matched_pairs"]) == len(differences)
        assert result["h3_verdict"]["verdict"] == verdict
        assert finding in result["h3_verdict"]["evidence"]

    def test_pairwise_analysis_covers_both_paradigms(self) -> None:
        from experiments.tradeoff import analyze_pairwise_comparisons_analysis

        a, b = _scores(0.9, 0), _scores(0.6, 1)
        profiles = {
            "a": _profile({"moons": a}, kernel_folds={"moons": b}),
            "b": _profile({"moons": b}, kernel_folds={"moons": a}),
        }
        result = analyze_pairwise_comparisons_analysis(profiles)
        vqc = result["vqc"]["per_dataset"]["moons"]["pairs"][0]
        kernel = result["kernel"]["per_dataset"]["moons"]["pairs"][0]
        assert vqc["p_value"] == kernel["p_value"]
        assert vqc["cliffs_delta"] == -kernel["cliffs_delta"] == 1.0

    @staticmethod
    def _baselines(**means: float) -> dict[str, dict[str, Any]]:
        out = {}
        for i, (name, mean) in enumerate(means.items()):
            scores = _scores(mean, 90 + i)
            out[name] = {
                "accuracy": {"moons": float(scores.mean())},
                "folds": {"moons": scores},
            }
        return out

    def test_quantum_wins_only_against_every_baseline(self) -> None:
        from experiments.tradeoff import analyze_quantum_vs_classical

        profiles = {
            "a": _profile({"moons": _scores(0.90, 0)}),
            "b": _profile({"moons": _scores(0.70, 1)}),
        }
        won = analyze_quantum_vs_classical(profiles, self._baselines(x=0.7, y=0.6))
        assert won["per_dataset"]["moons"]["best_quantum"] == "a"
        assert won["per_dataset"]["moons"]["quantum_wins"] is True
        assert won["summary"]["n_datasets_quantum_wins"] == 1

        # Ahead of both, but indistinguishable from the better one.
        close = analyze_quantum_vs_classical(profiles, self._baselines(x=0.895, y=0.6))
        entry = close["per_dataset"]["moons"]
        assert entry["best_quantum_acc"] > entry["baselines"]["x"]["acc"]
        assert entry["baselines"]["y"]["significant"]
        assert not entry["baselines"]["x"]["significant"]
        assert entry["quantum_wins"] is False

    def test_quantum_never_wins_without_baselines(self) -> None:
        from experiments.tradeoff import analyze_quantum_vs_classical

        result = analyze_quantum_vs_classical(
            {"a": _profile({"moons": _scores(0.9, 0)})}, {}
        )
        assert result["per_dataset"]["moons"]["quantum_wins"] is False

    def test_profiles_carry_matrices_and_the_interval_of_the_mean(
        self, tmp_path: Path
    ) -> None:
        from experiments.tradeoff import build_encoding_profiles, compute_final_ranking

        moons, iris = _scores(0.8, 0), _scores(0.9, 1)
        moons[1, 1] = NAN
        records = [
            {
                "encoding_name": "iqp",
                "encoding_params": {"n_features": n, "reps": 2},
                "status": "success",
                "result": {"datasets": {name: _dataset_result(matrix)}},
            }
            for n, name, matrix in ((2, "moons", moons), (4, "iris", iris))
        ]
        dirs = {}
        for stage in ("vqc", "kernel"):
            directory = tmp_path / stage
            directory.mkdir()
            (directory / "summary.json").write_text(json.dumps({"results": records}))
            dirs[stage] = str(directory)
        profile = build_encoding_profiles(dirs)["iqp"]
        for paradigm in ("vqc", "kernel"):
            np.testing.assert_array_equal(profile[f"{paradigm}_folds"]["moons"], moons)
            assert profile[f"{paradigm}_mean_ci"] == pytest.approx(
                list(suite_mean_ci([moons, iris]))
            )
        ranking = compute_final_ranking({"iqp": profile}, {})["rankings"][0]
        assert ranking["vqc_ci"] == profile["vqc_mean_ci"]
        assert ranking["vqc_ci"][0] < ranking["vqc_accuracy"] < ranking["vqc_ci"][1]


class TestPostAnalysis:
    @pytest.fixture
    def report(self, tmp_path: Path):
        from experiments.stage6_post_analysis import run_stage6_post_analysis

        def write(stage: str, results: dict[str, np.ndarray]) -> str:
            directory = tmp_path / stage
            directory.mkdir()
            records = [
                {
                    "encoding_name": name,
                    "encoding_params": {"n_features": 2},
                    "status": "success",
                    "result": {"datasets": {"moons": _dataset_result(matrix)}},
                }
                for name, matrix in results.items()
            ]
            (directory / "summary.json").write_text(json.dumps({"results": records}))
            return str(directory)

        self.vqc = {
            "angle": _scores(0.9, 0),
            "iqp": _scores(0.6, 1),
            "basis": _scores(0.6, 2),
        }
        self.kernel = {
            "angle": _scores(0.9, 3, runs=6),  # fewer runs than the VQC
            "iqp": _scores(0.9, 4, runs=6),
            "basis": _scores(0.6, 5, runs=6),
        }
        self.baseline = _scores(0.7, 6)
        return run_stage6_post_analysis(
            write("vqc", {**self.vqc, "classical_svm_rbf": self.baseline}),
            write("kernel", self.kernel),
            str(tmp_path / "out"),
        )

    def test_vqc_against_kernel(self, report: Any) -> None:
        entries = {
            name: datasets["moons"]
            for name, datasets in report.vqc_vs_kernel["per_encoding"].items()
        }
        expected = {
            name: compare_cv_scores(self.vqc[name][:6], self.kernel[name])["p_value"]
            for name in self.vqc
        }
        assert {n: e["p_value"] for n, e in entries.items()} == expected
        assert {n: e["significant"] for n, e in entries.items()} == dict(
            zip(expected, holm_bonferroni_correction(list(expected.values())))
        )
        assert entries["iqp"]["significant"] and not entries["angle"]["significant"]

    def test_vqc_against_kernel_is_corrected_over_encodings(self) -> None:
        """Three comparisons at raw p = 0.005, 0.03 and 0.5: Holm keeps the first."""
        from scipy import stats

        from experiments.stage6_post_analysis import (
            EncodingDatasetProfile,
            compare_vqc_vs_kernel,
        )

        def profile(name: str, paradigm: str, scores: np.ndarray) -> dict[str, Any]:
            metrics = compute_ci_metrics(scores)
            return {
                "moons": EncodingDatasetProfile(
                    encoding_name=name,
                    dataset="moons",
                    paradigm=paradigm,
                    fold_accuracies=scores,
                    mean_accuracy=metrics["mean"],
                    std_accuracy=metrics["std"],
                    ci_lower=metrics["ci_lower"],
                    ci_upper=metrics["ci_upper"],
                    n_observations=scores.size,
                )
            }

        noise = np.random.default_rng(0).normal(size=(10, 5))
        noise = 0.02 * (noise - noise.mean()) / noise.std(ddof=1)
        error = 0.02 * math.sqrt(1 / 50 + 1 / 4)
        vqc, kernel = {}, {}
        targets = {"angle": 0.005, "iqp": 0.03, "basis": 0.5}
        for name, p_value in targets.items():
            shift = stats.t.isf(p_value / 2, 49) * error
            vqc[name] = profile(name, "vqc", 0.5 + shift + noise)
            kernel[name] = profile(name, "kernel", np.full((10, 5), 0.5))
        result = compare_vqc_vs_kernel(vqc, kernel)["per_encoding"]
        for name, p_value in targets.items():
            assert result[name]["moons"]["p_value"] == pytest.approx(p_value)
        assert [result[n]["moons"]["significant"] for n in targets] == [
            True,
            False,
            False,
        ]

    def test_quantum_against_classical(self, report: Any) -> None:
        entry = report.quantum_vs_classical["per_dataset"]["moons"]
        (comparison,) = entry["baselines"].values()
        assert comparison["best_quantum_encoding"] == "angle"
        assert (
            comparison["p_value"]
            == compare_cv_scores(self.vqc["angle"], self.baseline)["p_value"]
        )
        assert comparison["significant"]

    def test_report_is_valid_json(self, report: Any) -> None:
        text = json.dumps(report.to_dict(), allow_nan=False, default=float)
        assert "fold_accuracies" not in text
        assert report.vqc_profiles["angle"]["moons"].n_observations == 50


class TestStage6Splits:
    """End to end: runs get their own splits, shared by every model."""

    @pytest.fixture(scope="class")
    def results(self) -> dict[str, dict[str, Any]]:
        from encoding_atlas import get_encoding
        from experiments.config import ExperimentConfig
        from experiments.runner import (
            _handle_classical_baseline,
            _handle_kernel,
            _handle_vqc,
        )

        def config(stage: str) -> ExperimentConfig:
            return ExperimentConfig(
                stage=stage,
                base_seed=42,
                backend="pennylane",
                encoding_specs=[],
                analysis_params={
                    "datasets": ["xor", "moons"],
                    "n_runs": 3,
                    "n_folds": 3,
                    "n_inner_folds": 2,
                    "max_samples": 40,
                    "feature_ranges": [[0.0, math.pi], [0.0, 2 * math.pi]],
                    "vqc_params": {"n_var_layers": 1, "lr": 0.05, "epochs": 2},
                },
                output_dir="unused",
            )

        vqc, kernel = config("vqc"), config("kernel")
        angle = get_encoding("angle", n_features=2)
        iqp = get_encoding("iqp", n_features=2, reps=1)
        return {
            "vqc_angle": _handle_vqc(angle, vqc, vqc.stage_seed)["datasets"],
            "kernel_angle": _handle_kernel(angle, kernel, kernel.stage_seed)[
                "datasets"
            ],
            "kernel_iqp": _handle_kernel(iqp, kernel, kernel.stage_seed + 1)[
                "datasets"
            ],
            "svm": _handle_classical_baseline("svm_rbf", vqc, vqc.stage_seed)[
                "datasets"
            ],
        }

    def test_every_model_uses_the_same_distinct_splits(self, results: Any) -> None:
        for dataset, base in (("xor", 42), ("moons", 43)):
            for name, datasets in results.items():
                assert datasets[dataset]["status"] == "success", (name, dataset)
                seeds = [r["cv_fold_seed"] for r in datasets[dataset]["runs"]]
                assert seeds == [base, base + 100_000, base + 200_000]

    def test_results_feed_the_statistics(self, results: Any) -> None:
        for datasets in results.values():
            matrix = cv_score_matrix(datasets["moons"])
            assert matrix.shape == (3, 3)
            assert datasets["moons"]["protocol"]["n_runs"] == 3
            metrics = compute_ci_metrics(matrix)
            assert datasets["moons"]["mean_test_accuracy"] == pytest.approx(
                metrics["mean"]
            )
            assert datasets["moons"]["ci_95_lower"] == pytest.approx(
                metrics["ci_lower"]
            )

    def test_splits_reach_the_data(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The recorded seeds are the ones the rows were split with."""
        import experiments.classification as classification
        from experiments.config import ExperimentConfig
        from experiments.runner import _handle_classical_baseline

        captured: list[Any] = []
        real = classification.assemble_nested_result

        def spy(runs, outcomes, **kwargs):
            captured.append(runs)
            return real(runs, outcomes, **kwargs)

        monkeypatch.setattr(classification, "assemble_nested_result", spy)
        config = ExperimentConfig(
            stage="vqc",
            base_seed=42,
            backend="pennylane",
            encoding_specs=[],
            analysis_params={
                "datasets": ["moons"],
                "n_runs": 3,
                "n_folds": 3,
                "max_samples": 40,
            },
            output_dir="unused",
        )
        _handle_classical_baseline("svm_rbf", config, config.stage_seed)
        (runs,) = captured
        # One dataset, generated with the seed of run 0, split anew by each run
        # with exactly the seeds the configuration defines.
        _, y = load_raw_dataset("moons", seed=42, max_samples=40)
        assert len(runs) == 3
        for run, data in enumerate(runs):
            np.testing.assert_array_equal(data.y, y)
            expected = nested_splits(
                y,
                n_outer=3,
                outer_seed=config.cv_fold_seed(0, run),
                n_inner=3,
                inner_seed=lambda o, r=run: config.inner_cv_seed(0, o, r),
            )
            assert len(data.splits) == len(expected) == 3 * (1 + 3)
            for split, reference in zip(data.splits, expected):
                np.testing.assert_array_equal(split.train_idx, reference.train_idx)
                np.testing.assert_array_equal(split.eval_idx, reference.eval_idx)
        layouts = {
            tuple(s.eval_idx.tobytes() for s in data.splits if s.is_outer)
            for data in runs
        }
        assert len(layouts) == 3
