"""Hypothesis verdicts claim no more than their tests establish.

A verdict is published with the atlas as a word and a sentence of evidence
(:func:`encoding_atlas.atlas.hypothesis_verdicts`). These tests hold both to
the statistics behind them: a difference or correlation that is not
significant refutes nothing, and the depth effect of H4 is one between
circuits of equal width.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import stats

from experiments.tradeoff import (
    analyze_barren_plateau_onset,
    analyze_equivariant_vs_general,
    analyze_expressibility_vs_accuracy,
    analyze_vqc_vs_kernel_ranking,
    build_trainability_records,
)

# =============================================================================
# H1: expressibility and accuracy
# =============================================================================


def _h1(accuracies: list[float]) -> dict[str, Any]:
    """H1's verdict for encodings of increasing expressibility."""
    profiles = {
        f"enc{i}": {
            "is_entangling": True,
            "expressibility": 0.1 * i,
            "vqc_accuracy": {"toy": accuracy},
        }
        for i, accuracy in enumerate(accuracies)
    }
    result = analyze_expressibility_vs_accuracy(profiles)
    rho, p_value = stats.spearmanr(np.arange(len(accuracies)), accuracies)
    assert result["overall"]["rho"] == pytest.approx(rho)
    assert result["overall"]["p_value"] == pytest.approx(p_value)
    verdict: dict[str, Any] = result["h1_verdict"]
    return verdict


class TestH1:
    def test_a_significant_negative_correlation_refutes(self) -> None:
        verdict = _h1([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
        assert verdict["verdict"] == "refuted"
        assert "negatively correlated" in verdict["evidence"]

    @pytest.mark.parametrize(
        ("accuracies", "trend"),
        [
            ([0.5, 0.9, 0.4, 0.8, 0.3, 0.7, 0.6, 0.35], "negative"),
            ([0.35, 0.6, 0.7, 0.3, 0.8, 0.4, 0.9, 0.5], "positive"),
        ],
    )
    def test_a_trend_that_is_not_significant_decides_nothing(
        self, accuracies: list[float], trend: str
    ) -> None:
        verdict = _h1(accuracies)
        assert verdict["test_statistic"]["p_value"] > 0.10
        assert verdict["verdict"] == "inconclusive"
        assert f"Weak {trend} trend" in verdict["evidence"]

    def test_a_significant_positive_correlation_does_not_refute_by_sign(self) -> None:
        # Rising, except that the most expressible encoding does badly.
        verdict = _h1([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.35])
        assert verdict["verdict"] == "supported"


# =============================================================================
# H2: equivariant encodings on symmetric data
# =============================================================================


def _folds(mean: float, seed: int, spread: float = 0.03) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(mean + rng.normal(0.0, spread, size=(10, 5)), 0.0, 1.0)


def _h2(means: dict[str, tuple[float, float]], spread: float = 0.03) -> dict[str, Any]:
    """H2's result for ``dataset -> (equivariant mean, general mean)``.

    ``so2_equivariant`` is the matching symmetry on circles, and
    ``swap_equivariant`` on xor; both count as equivariant elsewhere.
    """

    def profile(index: int, seed: int, only: set[str], **extra: Any) -> dict[str, Any]:
        folds = {
            ds: _folds(pair[index], seed + 10 * k, spread)
            for k, (ds, pair) in enumerate(means.items())
            if ds in only
        }
        return {
            "vqc_folds": folds,
            "vqc_accuracy": {ds: float(f.mean()) for ds, f in folds.items()},
            **extra,
        }

    everything = set(means)
    return analyze_equivariant_vs_general(
        {
            "so2_equivariant": profile(0, 1, everything - {"xor"}, is_equivariant=True),
            "swap_equivariant": profile(
                0, 2, everything - {"circles"}, is_equivariant=True
            ),
            "angle": profile(1, 3, everything),
            "iqp": profile(1, 4, everything),
        }
    )


class TestH2:
    def test_no_significant_difference_refutes_nothing(self) -> None:
        """The published data: equivariant ahead on both datasets, neither
        difference significant. That is no evidence for the general encodings."""
        result = _h2({"circles": (0.72, 0.70), "xor": (0.72, 0.70)}, spread=0.12)
        datasets = result["symmetric_datasets"]
        assert not any(r["significant"] for r in datasets.values())
        verdict = result["h2_verdict"]
        assert verdict["verdict"] == "inconclusive"
        assert "do not differ significantly on any of 2" in verdict["evidence"]
        for name, r in datasets.items():
            assert f"{name} {100 * r['mean_difference']:+.1f}" in verdict["evidence"]

    @pytest.mark.parametrize(
        ("means", "verdict", "finding"),
        [
            (
                {"circles": (0.6, 0.9), "xor": (0.8, 0.8)},
                "refuted",
                "significantly more accurate on 1 of 2",
            ),
            (
                {"circles": (0.6, 0.9), "xor": (0.6, 0.9)},
                "refuted",
                "significantly more accurate on 2 of 2",
            ),
            (
                {"circles": (0.9, 0.6), "xor": (0.6, 0.9)},
                "inconclusive",
                "Mixed results on symmetric datasets",
            ),
            (
                {"circles": (0.9, 0.6), "xor": (0.9, 0.6), "iris": (0.8, 0.8)},
                "supported",
                "outperform on 2 symmetric datasets",
            ),
            (
                {"circles": (0.9, 0.6), "xor": (0.9, 0.6), "iris": (0.9, 0.6)},
                "inconclusive",
                "not symmetry-specific",
            ),
        ],
    )
    def test_verdict_follows_the_significant_differences(
        self, means: dict[str, tuple[float, float]], verdict: str, finding: str
    ) -> None:
        result = _h2(means)["h2_verdict"]
        assert result["verdict"] == verdict
        assert finding in result["evidence"]

    def test_counts_are_published(self) -> None:
        result = _h2({"circles": (0.9, 0.6), "xor": (0.6, 0.9), "iris": (0.9, 0.6)})
        assert result["h2_verdict"]["test_statistic"] == {
            "sym_wins": 1,
            "sym_losses": 1,
            "non_sym_wins": 1,
        }


# =============================================================================
# H4: depth and gradient variance at equal width
# =============================================================================


def _circuits(
    log_variance: Any, families: tuple[str, ...] = ("A", "B")
) -> dict[str, dict[str, Any]]:
    """Two encodings per family whose depth grows with width and with ``reps``."""
    profiles = {}
    for f, family in enumerate(families):
        for e in range(2):
            records = []
            for width in (2, 4, 6, 8):
                for reps in (1, 2, 3):
                    depth = width + (3 + e) * reps
                    records.append(
                        {
                            "n_qubits": width,
                            "depth": depth,
                            "gradient_variance": float(
                                np.exp(log_variance(depth, width, f, reps + 7 * e))
                            ),
                        }
                    )
            profiles[f"{family}{e}"] = {
                "family": family,
                "trainability_records": records,
            }
    return profiles


def _noise(*key: float) -> float:
    seed = [int(1000 * k) % 100_003 for k in key]
    return float(np.random.default_rng(seed).normal(0.0, 0.05))


class TestH4:
    def test_a_width_effect_is_not_a_depth_effect(self) -> None:
        """Variance that depends on width alone, with depth growing with width.

        Across widths the correlation is strong; between circuits of equal
        width there is nothing for depth to explain."""
        profiles = _circuits(lambda d, w, f, k: -0.5 * w + _noise(d, w, f, k))
        rows = [r for p in profiles.values() for r in p["trainability_records"]]
        pooled = stats.spearmanr(
            [r["depth"] for r in rows], [r["gradient_variance"] for r in rows]
        )
        assert pooled.statistic < -0.5 and pooled.pvalue < 1e-4

        result = analyze_barren_plateau_onset(profiles)
        assert result["depth_partial_p"] > 0.05
        assert result["h4_verdict"]["verdict"] != "supported"

    def test_a_depth_effect_survives_a_width_effect(self) -> None:
        profiles = _circuits(lambda d, w, f, k: -0.3 * d - 0.5 * w)
        result = analyze_barren_plateau_onset(profiles)
        assert result["h4_verdict"]["verdict"] == "supported"
        assert "equal width" in result["h4_verdict"]["evidence"]
        assert result["depth_partial_corr"] < -0.95
        for family in ("A", "B"):
            fit = result["per_family"][family]
            assert fit["slope"] == pytest.approx(-0.3)  # not the pooled -0.6
            assert fit["r_squared"] == pytest.approx(1.0)

    def test_centring_equals_one_intercept_per_width(self) -> None:
        profiles = _circuits(lambda d, w, f, k: -0.1 * d - 0.4 * w + _noise(d, w, f, k))
        rows = [
            (r["depth"], np.log(r["gradient_variance"]), p["family"] == "B", w)
            for p in profiles.values()
            for r in p["trainability_records"]
            for w in [r["n_qubits"]]
        ]
        depth, logv, family = (np.array([r[i] for r in rows], float) for i in range(3))
        dummies = np.array([[float(r[3] == w) for w in (2, 4, 6, 8)] for r in rows])
        design = np.column_stack([dummies, family])

        def residual(v: np.ndarray) -> np.ndarray:
            fitted: np.ndarray = design @ np.linalg.lstsq(design, v, rcond=None)[0]
            return np.round(v - fitted, 9)

        expected = stats.spearmanr(residual(depth), residual(logv))
        result = analyze_barren_plateau_onset(profiles)
        assert result["depth_partial_corr"] == pytest.approx(expected.statistic)
        assert result["depth_partial_p"] == pytest.approx(expected.pvalue)

    def test_depth_that_only_follows_width_has_no_slope(self) -> None:
        profiles = {
            f"enc{i}": {
                "family": "A" if i < 2 else "B",
                "trainability_records": [
                    {"n_qubits": w, "depth": w, "gradient_variance": 0.5**w}
                    for w in (2, 4, 6)
                ],
            }
            for i in range(4)
        }
        result = analyze_barren_plateau_onset(profiles)
        assert result["per_family"]["A"]["status"] == "constant_depth"
        assert result["h4_verdict"]["verdict"] == "inconclusive"

    def test_records_carry_the_number_of_qubits(self) -> None:
        def record(**result: Any) -> dict[str, Any]:
            return {
                "encoding_name": "amplitude",
                "encoding_params": {"n_features": 8},
                "result": result,
            }

        records = build_trainability_records(
            [record(depth=8, n_qubits=3)], [record(gradient_variance=0.2)]
        )["amplitude"]
        assert (records[0]["n_features"], records[0]["n_qubits"]) == (8, 3)


# =============================================================================
# H6: VQC and kernel rankings
# =============================================================================


def _h6(kernel_orders: list[list[int]]) -> dict[str, Any]:
    """H6's result when dataset ``k`` ranks the kernels by ``kernel_orders[k]``."""
    n = len(kernel_orders[0])
    result = analyze_vqc_vs_kernel_ranking(
        {
            f"enc{i}": {
                "vqc_accuracy": {
                    f"ds{k}": 0.5 + 0.01 * i for k in range(len(kernel_orders))
                },
                "kernel_accuracy": {
                    f"ds{k}": 0.5 + 0.01 * order[i]
                    for k, order in enumerate(kernel_orders)
                },
            }
            for i in range(n)
        }
    )
    verdict: dict[str, Any] = result["h6_verdict"]
    return verdict


SAME = list(range(10))
SHUFFLED = [4, 8, 1, 6, 0, 9, 3, 5, 7, 2]  # tau = 0.02


class TestH6:
    def test_a_small_p_value_means_the_rankings_agree(self) -> None:
        """One of three datasets ranks both alike. That is a significant
        *correlation*; it used to be reported as a significant difference."""
        verdict = _h6([SAME, SHUFFLED, SHUFFLED])
        assert verdict["test_statistic"]["n_significant"] == 1
        assert verdict["verdict"] == "supported"
        assert "significantly correlated on 1/3 datasets" in verdict["evidence"]
        assert verdict["confidence"] == "moderate"

    def test_agreement_nowhere_is_the_strongest_support(self) -> None:
        verdict = _h6([SHUFFLED, SHUFFLED])
        assert verdict["test_statistic"]["n_significant"] == 0
        assert (verdict["verdict"], verdict["confidence"]) == ("supported", "high")

    def test_equal_rankings_refute(self) -> None:
        assert _h6([SAME, SAME])["verdict"] == "refuted"
