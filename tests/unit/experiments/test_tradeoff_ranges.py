"""Stage 7 reads every input-dependent property at the selected feature range.

Stage 6 selects each encoding's feature range by nested cross-validation.
The atlas then reports expressibility, entanglement, trainability and noise
resilience at that encoding's *operating range* — the range its headline
circuit selected most often — so a property and the accuracy beside it
describe the same input regime. The same properties are also reported at the
reference range [0, 2π]; H4 and H3 compare configurations in that one shared
regime, and so do the noise metrics, whose expressibility ratio degenerates at
narrow ranges; and results produced before ranges were selected are read
exactly as before.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from experiments.nested_cv import REFERENCE_RANGE, range_key
from experiments.tradeoff import (
    analyze_range_selection,
    benchmarked_configurations,
    build_encoding_profiles,
    record_input_range,
    selected_range_counts,
)

PI = math.pi
NARROW, MID, REF = (0.0, PI / 2), (0.0, PI), REFERENCE_RANGE


def _record(
    name: str, params: dict[str, Any], input_range=None, **result: Any
) -> dict[str, Any]:
    record = {
        "encoding_name": name,
        "encoding_params": params,
        "status": "success",
        "result": result,
    }
    if input_range is not None:
        record["input_range"] = list(input_range)
    return record


def _write(root: Path, stage: str, records: list[dict[str, Any]]) -> str:
    directory = root / stage
    directory.mkdir()
    (directory / "summary.json").write_text(
        json.dumps({"results": records}), encoding="utf-8"
    )
    return str(directory)


def _dataset(
    nested: float, reference: float, counts: dict[tuple, int]
) -> dict[str, Any]:
    return {
        "status": "success",
        "mean_test_accuracy": nested,
        "reference_range_accuracy": reference,
        "selected_range_counts": {range_key(r): n for r, n in counts.items()},
    }


@pytest.fixture
def stage_dirs(tmp_path: Path) -> dict[str, str]:
    """IQP's 4-feature circuit selects [0, π/2] most often; its 2-feature
    circuit selects [0, 2π] — which must not decide the 4-feature profile."""
    vqc = [
        _record(
            "iqp",
            {"n_features": 2, "reps": 2},
            datasets={
                "moons": _dataset(0.70, 0.60, {REF: 50, NARROW: 0}),
            },
        ),
        _record(
            "iqp",
            {"n_features": 4, "reps": 2},
            datasets={
                "iris": _dataset(0.90, 0.55, {NARROW: 30, MID: 15, REF: 5}),
                "wine": _dataset(0.80, 0.60, {NARROW: 10, MID: 30, REF: 10}),
            },
        ),
        _record(
            "angle",
            {"n_features": 4},
            datasets={
                "iris": _dataset(0.85, 0.85, {MID: 25, REF: 25}),  # tie -> wider
            },
        ),
        _record(
            "classical_svm_rbf", {}, datasets={"iris": _dataset(0.99, 0.99, {REF: 50})}
        ),
    ]
    kernel = [
        _record(
            "iqp",
            {"n_features": 4, "reps": 2},
            datasets={
                "iris": _dataset(0.95, 0.65, {MID: 50}),
            },
        ),
        _record(
            "angle",
            {"n_features": 4},
            datasets={"iris": _dataset(0.97, 0.96, {REF: 50})},
        ),
    ]
    expressibility = []
    for name, params in (("iqp", {"reps": 2}), ("angle", {})):
        for nf in (2, 4, 6):
            for r, value in ((REF, 0.9), (NARROW, 0.3), (MID, 0.6)):
                expressibility.append(
                    _record(
                        name,
                        {"n_features": nf, **params},
                        r,
                        expressibility=value + nf / 100,
                    )
                )
    trainability = [
        _record(
            "iqp",
            {"n_features": 4, "reps": 2},
            REF,
            gradient_variance=0.01,
            trainability_estimate=0.2,
            barren_plateau_risk="high",
        ),
        _record(
            "iqp",
            {"n_features": 4, "reps": 2},
            NARROW,
            gradient_variance=0.05,
            trainability_estimate=0.6,
            barren_plateau_risk="low",
        ),
        _record(
            "iqp",
            {"n_features": 4, "reps": 1},
            REF,
            gradient_variance=0.02,
            trainability_estimate=0.3,
            barren_plateau_risk="low",
        ),
        _record(
            "iqp",
            {"n_features": 4, "reps": 1},
            NARROW,
            gradient_variance=0.09,
            trainability_estimate=0.9,
            barren_plateau_risk="low",
        ),
    ]
    entanglement = [  # measured at the reference range only
        _record("iqp", {"n_features": 4, "reps": 2}, REF, entanglement_capability=0.7),
    ]
    noise = [
        _record(
            "iqp",
            {"n_features": 4, "reps": 2},
            REF,
            noisy_medium_expressibility_change=0.2,
        ),
        _record(
            "iqp",
            {"n_features": 4, "reps": 2},
            NARROW,
            noisy_medium_expressibility_change=0.05,
        ),
    ]
    resources = [
        _record(
            "iqp",
            {"n_features": 4, "reps": reps},
            depth=10 * reps,
            gate_count=1,
            two_qubit_gates=1,
            parameter_count=0,
        )
        for reps in (1, 2)
    ] + [
        _record(
            "angle",
            {"n_features": 4},
            depth=1,
            gate_count=4,
            two_qubit_gates=0,
            parameter_count=0,
        )
    ]
    return {
        "vqc": _write(tmp_path, "vqc", vqc),
        "kernel": _write(tmp_path, "kernel", kernel),
        "expressibility": _write(tmp_path, "expressibility", expressibility),
        "trainability": _write(tmp_path, "trainability", trainability),
        "entanglement": _write(tmp_path, "entanglement", entanglement),
        "noise": _write(tmp_path, "noise", noise),
        "resources": _write(tmp_path, "resources", resources),
    }


@pytest.fixture
def profiles(stage_dirs: dict[str, str]) -> dict[str, dict[str, Any]]:
    return build_encoding_profiles(stage_dirs)


class TestRecordRange:
    def test_top_level_result_level_and_legacy(self) -> None:
        assert record_input_range({"input_range": [0, 1]}) == (0.0, 1.0)
        assert record_input_range({"result": {"input_range": [0, 2]}}) == (0.0, 2.0)
        assert record_input_range({"result": {}}) == REFERENCE_RANGE
        assert (
            record_input_range({"input_range": None, "result": {}}) == REFERENCE_RANGE
        )


class TestOperatingRange:
    def test_counts_come_from_the_headline_circuit_only(
        self, stage_dirs: dict[str, str]
    ) -> None:
        from experiments.tradeoff import load_stage_results

        anchors = benchmarked_configurations(stage_dirs)
        counts = selected_range_counts(
            load_stage_results(stage_dirs["vqc"]), "iqp", anchors["iqp"], 4
        )
        assert counts == {range_key(NARROW): 40, range_key(MID): 45, range_key(REF): 15}
        assert selected_range_counts(
            load_stage_results(stage_dirs["vqc"]), "iqp", anchors["iqp"], 2
        ) == {
            range_key(REF): 50,
            range_key(NARROW): 0,
        }

    def test_modal_range(self, profiles) -> None:
        assert profiles["iqp"]["operating_range"] == list(MID)
        assert profiles["iqp"]["property_range"] == list(MID)
        assert profiles["iqp"]["kernel_operating_range"] == list(MID)

    def test_tie_goes_to_the_wider_range(self, profiles) -> None:
        assert profiles["angle"]["operating_range"] == list(REF)

    def test_no_selection_means_reference(self, profiles) -> None:
        assert profiles["basis"]["operating_range"] is None
        assert profiles["basis"]["property_range"] == list(REF)


class TestPropertiesAtTheOperatingRange:
    def test_headline_properties(self, profiles) -> None:
        assert profiles["iqp"]["expressibility"] == pytest.approx(
            0.64
        )  # MID at 4 features
        assert profiles["angle"]["expressibility"] == pytest.approx(0.94)  # REF

    def test_reference_properties(self, profiles) -> None:
        assert profiles["iqp"]["expressibility_reference"] == pytest.approx(0.94)
        assert profiles["iqp"]["trainability_estimate_reference"] == pytest.approx(0.2)
        assert profiles["iqp"]["entanglement_capability_reference"] == pytest.approx(
            0.7
        )
        assert profiles["iqp"]["noise_resilience_reference"] == pytest.approx(0.8)

    def test_a_property_missing_at_the_operating_range_stays_missing(
        self, profiles
    ) -> None:
        """IQP's entanglement and trainability were not measured at [0, π]:
        no value is borrowed from another range."""
        assert profiles["iqp"]["entanglement_capability"] is None
        assert profiles["iqp"]["trainability_estimate"] is None
        assert profiles["iqp"]["noise_resilience_operating"] is None

    def test_noise_is_compared_at_the_reference_range(self, profiles) -> None:
        assert profiles["iqp"]["noise_resilience"] == pytest.approx(0.8)
        assert profiles["iqp"]["noise_resilience_reference"] == pytest.approx(0.8)

    def test_scaling_curve_holds_the_range_fixed(self, profiles) -> None:
        assert profiles["iqp"]["expressibility_scaling"] == pytest.approx(
            {2: 0.62, 4: 0.64, 6: 0.66}
        )
        assert profiles["angle"]["expressibility_scaling"] == pytest.approx(
            {2: 0.92, 4: 0.94, 6: 0.96}
        )

    def test_h4_records_use_the_reference_range(self, profiles) -> None:
        records = profiles["iqp"]["trainability_records"]
        assert sorted((r["depth"], r["gradient_variance"]) for r in records) == [
            (10, 0.02),
            (20, 0.01),
        ]

    def test_accuracy_at_the_reference_range(self, profiles) -> None:
        assert profiles["iqp"]["vqc_accuracy"] == {
            "moons": 0.70,
            "iris": 0.90,
            "wine": 0.80,
        }
        assert profiles["iqp"]["vqc_accuracy_reference"] == {
            "moons": 0.60,
            "iris": 0.55,
            "wine": 0.60,
        }
        assert profiles["iqp"]["kernel_accuracy_reference"] == {"iris": 0.65}


def test_operating_range_selects_properties_end_to_end(stage_dirs, profiles) -> None:
    """Moving the selection to [0, π/2] moves every property with it."""
    path = Path(stage_dirs["vqc"]) / "summary.json"
    data = json.loads(path.read_text())
    for record in data["results"]:
        if (
            record["encoding_name"] == "iqp"
            and record["encoding_params"]["n_features"] == 4
        ):
            for ds in record["result"]["datasets"].values():
                ds["selected_range_counts"] = {range_key(NARROW): 50}
    path.write_text(json.dumps(data))
    moved = build_encoding_profiles(stage_dirs)["iqp"]
    assert moved["operating_range"] == list(NARROW)
    assert moved["expressibility"] == pytest.approx(0.34)
    assert moved["trainability_estimate"] == pytest.approx(0.6)
    assert moved["noise_resilience_operating"] == pytest.approx(0.95)
    assert moved["noise_resilience"] == pytest.approx(0.8)  # reference range, unmoved
    assert (
        moved["expressibility_reference"] == profiles["iqp"]["expressibility_reference"]
    )


def test_results_without_selection_read_the_reference_range(tmp_path: Path) -> None:
    """The pre-selection schema: no counts, no recorded ranges."""
    dirs = {
        "vqc": _write(
            tmp_path,
            "vqc",
            [
                _record(
                    "iqp",
                    {"n_features": 4, "reps": 2},
                    datasets={"iris": {"status": "success", "mean_test_accuracy": 0.7}},
                ),
            ],
        ),
        "expressibility": _write(
            tmp_path,
            "expressibility",
            [
                _record("iqp", {"n_features": 4, "reps": 2}, expressibility=0.42),
            ],
        ),
    }
    profile = build_encoding_profiles(dirs)["iqp"]
    assert profile["operating_range"] is None
    assert profile["expressibility"] == 0.42
    assert profile["expressibility_reference"] == 0.42
    assert profile["vqc_accuracy_reference"] is None


class TestRangeSelectionAnalysis:
    def test_summary(self, profiles) -> None:
        result = analyze_range_selection(profiles)
        iqp = result["per_encoding"]["iqp"]
        assert iqp["operating_range_label"] == "[0, π]"
        assert iqp["vqc_mean_accuracy_selected"] == pytest.approx(0.80)
        assert iqp["vqc_mean_accuracy_reference"] == pytest.approx(0.5833333333)
        assert iqp["vqc_selection_gain"] == pytest.approx(0.80 - 0.5833333333)
        assert iqp["expressibility_reference"] == pytest.approx(0.94)
        assert result["operating_range_not_reference"] == ["iqp"]
        assert result["n_operating_range_not_reference"] == 1
        assert result["reference_range"] == list(REFERENCE_RANGE)
        # Two encodings with both accuracies: too few to rank.
        assert result["rankings"] == {}

    def test_rankings(self) -> None:
        profiles = {
            name: {
                "operating_range": list(REF),
                "vqc_accuracy": {"d": sel},
                "vqc_accuracy_reference": {"d": ref},
            }
            for name, sel, ref in (
                ("a", 0.9, 0.5),
                ("b", 0.8, 0.6),
                ("c", 0.7, 0.7),
                ("d", 0.6, 0.8),
            )
        }
        ranking = analyze_range_selection(profiles)["rankings"]["vqc"]
        assert ranking["kendall_tau_selected_vs_reference"] == pytest.approx(-1.0)
        assert ranking["top3_selected"] == ["a", "b", "c"]
        assert ranking["top3_reference"] == ["d", "c", "b"]
        assert ranking["mean_selection_gain"] == pytest.approx(0.1)


class TestAlignmentAtBothRegimes:
    def test_kta_analysis_reports_both_regimes(self) -> None:
        from experiments.tradeoff import analyze_kta_vs_accuracy

        names = [f"e{i}" for i in range(6)]
        profiles = {
            n: {
                # Selected: alignment unrelated to accuracy. Reference: identical order.
                "kernel_kta": {"d": float((3, 0, 4, 1, 5, 2)[i])},
                "kernel_accuracy": {"d": float(i)},
                "kernel_kta_reference": {"d": float(i)},
                "kernel_accuracy_reference": {"d": float(i) / 10},
            }
            for i, n in enumerate(names)
        }
        result = analyze_kta_vs_accuracy(profiles, datasets=["d"])
        assert result["at_reference_range"]["overall"]["rho"] == pytest.approx(1.0)
        assert result["at_reference_range"]["kta_is_useful_proxy"] is True
        assert result["at_reference_range"]["range"] == list(REF)
        assert result["overall"]["n_pairs"] == 6
        assert result["overall"]["rho"] < 0.5

    def test_kernel_alignment_is_aggregated_per_range(self) -> None:
        """Stage 6b records, per range, the mean alignment of the outer training kernels."""
        import numpy as np

        from experiments.classification import (
            FitOutcome,
            NestedFeatures,
            assemble_nested_result,
        )
        from experiments.nested_cv import Split

        idx = np.arange(4)
        splits = [
            Split(0, None, idx, idx),
            Split(0, 0, idx, idx),
            Split(1, None, idx, idx),
            Split(1, 0, idx, idx),
        ]
        data = NestedFeatures(
            y=np.zeros(4, dtype=np.intp),
            splits=splits,
            ranges=(NARROW, REF),
            features={},
        )
        outcomes = {}
        for i, s in enumerate(splits):
            for r, kta in ((NARROW, 0.2), (REF, 0.6)):
                metrics = (
                    {"centered_kernel_target_alignment": kta + 0.1 * s.outer_fold}
                    if s.is_outer
                    else {}
                )
                outcomes[(0, i, r)] = FitOutcome("success", 0.5, metrics)
        result = assemble_nested_result(
            data,
            outcomes,
            n_runs=1,
            reference_range=REF,
            ci_seed=0,
            run_metadata=lambda run: {},
            deterministic=True,
        )
        sensitivity = result["range_sensitivity"]
        assert sensitivity[range_key(NARROW)][
            "centered_kernel_target_alignment"
        ] == pytest.approx(0.25)
        assert sensitivity[range_key(REF)][
            "centered_kernel_target_alignment"
        ] == pytest.approx(0.65)


class TestVqcVsKernelRanking:
    def test_tied_accuracies_count_as_ties(self) -> None:
        """Kendall's tau-b on the accuracies: two encodings with identical
        kernel accuracy (bit-identical kernels) are tied, not ordered."""
        from scipy.stats import kendalltau

        from experiments.tradeoff import analyze_vqc_vs_kernel_ranking

        vqc = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        ker = [0.95, 0.95, 0.80, 0.70, 0.60, 0.55]  # the first two tie
        profiles = {
            f"e{i}": {"vqc_accuracy": {"d": v}, "kernel_accuracy": {"d": k}}
            for i, (v, k) in enumerate(zip(vqc, ker))
        }
        result = analyze_vqc_vs_kernel_ranking(profiles, datasets=["d"])
        tau = kendalltau(vqc, ker).statistic
        assert result["per_dataset"]["d"]["tau"] == pytest.approx(tau)
        assert tau < 1.0  # the tie is not broken in the VQC's favour
        assert result["per_dataset"]["d"]["kernel_ranking"][:2] == ["e0", "e1"]


class TestMasterSummary:
    def test_feature_ranges_and_protocol(self, tmp_path: Path) -> None:
        from experiments.report import _build_master_summary

        tradeoff = tmp_path / "tradeoff"
        tradeoff.mkdir()
        (tradeoff / "rankings.json").write_text(
            json.dumps(
                {
                    "rankings": [
                        {
                            "encoding": "iqp",
                            "rank": 1,
                            "score": 0.5,
                            "is_pareto": True,
                            "is_simulable": False,
                            "depth": 6,
                            "kernel_accuracy": 0.9,
                        },
                    ]
                }
            )
        )
        (tradeoff / "range_selection.json").write_text(
            json.dumps(
                {
                    "per_encoding": {
                        "iqp": {
                            "operating_range": list(NARROW),
                            "kernel_operating_range": list(MID),
                            "vqc_mean_accuracy_reference": 0.55,
                            "kernel_mean_accuracy_reference": 0.62,
                            "expressibility_reference": 0.99,
                            "entanglement_capability_reference": 0.7,
                            "trainability_estimate_reference": 0.4,
                            "noise_resilience_reference": 0.0,
                        }
                    },
                    "rankings": {"vqc": {"kendall_tau_selected_vs_reference": 0.18}},
                }
            )
        )
        vqc = tmp_path / "vqc"
        vqc.mkdir()
        (vqc / "effective_config.json").write_text(
            json.dumps(
                {
                    "analysis_params": {
                        "n_folds": 5,
                        "n_inner_folds": 3,
                        "feature_ranges": [list(REF), list(NARROW)],
                    }
                }
            )
        )
        master = _build_master_summary({"vqc": str(vqc)}, str(tradeoff), None)
        profile = master["encoding_profiles"][0]
        assert master["schema_version"] == "1.1"
        assert profile["feature_range"] == list(NARROW)
        assert profile["kernel_feature_range"] == list(MID)
        assert profile["metrics"]["vqc_accuracy_reference"] == 0.55
        assert profile["metrics"]["expressibility_reference"] == 0.99
        protocol = master["feature_range_protocol"]
        assert protocol["candidate_ranges"] == [
            list(NARROW),
            list(REF),
        ]  # narrowest first
        assert protocol["n_inner_folds"] == 3
        assert protocol["kendall_tau_selected_vs_reference"] == {"vqc": 0.18}

    def test_no_protocol_for_results_without_selection(self, tmp_path: Path) -> None:
        from experiments.report import _feature_range_protocol

        vqc = tmp_path / "vqc"
        vqc.mkdir()
        (vqc / "effective_config.json").write_text(
            json.dumps({"analysis_params": {"n_folds": 5}})
        )
        assert _feature_range_protocol({"vqc": str(vqc)}, {}) is None
        assert _feature_range_protocol({}, {}) is None

    def test_reference_alignment_mean(self) -> None:
        from experiments.report import _mean_kernel_alignment

        key = range_key(REF)
        summary = {
            "results": [
                {
                    "status": "success",
                    "encoding_name": "iqp",
                    "result": {
                        "datasets": {
                            "a": {
                                "status": "success",
                                "centered_kernel_target_alignment": 0.9,
                                "range_sensitivity": {
                                    key: {"centered_kernel_target_alignment": 0.1}
                                },
                            },
                            "b": {
                                "status": "success",
                                "centered_kernel_target_alignment": 0.7,
                                "range_sensitivity": {
                                    key: {"centered_kernel_target_alignment": 0.3}
                                },
                            },
                        }
                    },
                }
            ]
        }
        assert _mean_kernel_alignment(summary) == {"iqp": pytest.approx(0.8)}
        assert _mean_kernel_alignment(summary, at_reference=True) == {
            "iqp": pytest.approx(0.2)
        }
