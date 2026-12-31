"""Tests for the bundled empirical atlas API.

Covers:
- ``EncodingProfile`` structure, immutability, and the ``metric()`` accessor.
- ``get_encoding_profile`` lookup by canonical name, dataset alias, and display
  name (case-insensitive), plus error handling.
- ``list_profiles`` / ``available_encodings`` completeness and rank ordering.
- ``rank_encodings`` ordering, direction defaults, limiting, ``None`` filtering,
  and input validation.
- ``pareto_front``, ``hypothesis_verdicts``, ``atlas_metadata`` content and the
  read-only / deep-copy guarantees.
- Cross-system consistency: the atlas vocabulary matches the recommender's
  canonical names and the encoding registry.

Run with: pytest tests/unit/atlas/test_atlas.py -v
"""

from __future__ import annotations

from types import MappingProxyType

import pytest

from encoding_atlas.atlas import (
    EncodingProfile,
    atlas_metadata,
    available_encodings,
    get_encoding_profile,
    hypothesis_verdicts,
    list_metrics,
    list_profiles,
    pareto_front,
    rank_encodings,
)

# Ground-truth facts that the bundled dataset must encode. These are taken
# directly from the consolidated benchmark results and must remain stable.
EXPECTED_N_ENCODINGS = 16
EXPECTED_CANONICAL_NAMES = frozenset(
    {
        "angle",
        "basis",
        "higher_order_angle",
        "iqp",
        "zz_feature_map",
        "pauli_feature_map",
        "data_reuploading",
        "hardware_efficient",
        "amplitude",
        "qaoa",
        "hamiltonian",
        "trainable",
        "symmetry_inspired",
        "so2_equivariant",
        "cyclic_equivariant",
        "swap_equivariant",
    }
)
# Previously {"angle", "basis", "higher_order_angle", "swap_equivariant"}: that
# front was computed from depths and trainabilities of circuits other than the
# benchmarked ones, and from a trainability column that was not a derivative.
# With every objective taken from the benchmarked circuit, angle is at least as
# good as every other encoding on all four objectives.
EXPECTED_PARETO = frozenset(
    {
        "amplitude",
        "angle",
        "basis",
        "data_reuploading",
        "hardware_efficient",
        "higher_order_angle",
        "iqp",
    }
)


# =========================================================================
# EncodingProfile structure
# =========================================================================


class TestEncodingProfile:
    """Structure, typing, immutability, and accessors of EncodingProfile."""

    def test_fields_have_expected_types(self) -> None:
        profile = get_encoding_profile("angle")
        assert isinstance(profile, EncodingProfile)
        assert isinstance(profile.name, str)
        assert isinstance(profile.display_name, str)
        assert isinstance(profile.family, str)
        assert isinstance(profile.rank, int)
        assert isinstance(profile.score, float)
        assert isinstance(profile.is_pareto, bool)
        assert isinstance(profile.is_simulable, bool)

    def test_metrics_is_read_only_mapping(self) -> None:
        profile = get_encoding_profile("angle")
        assert isinstance(profile.metrics, MappingProxyType)
        with pytest.raises(TypeError):
            profile.metrics["depth"] = 0  # type: ignore[index]

    def test_profile_is_frozen(self) -> None:
        profile = get_encoding_profile("angle")
        with pytest.raises((AttributeError, TypeError)):
            profile.rank = 99  # type: ignore[misc]

    def test_metric_returns_value(self) -> None:
        angle = get_encoding_profile("angle")
        assert angle.metric("kernel_accuracy") == pytest.approx(0.9626109835798937)
        # The benchmarked AngleEncoding(rotation="Y") has reps=1: one layer of
        # rotations. The atlas used to report 2, the depth of reps=2.
        assert angle.metric("depth") == 1

    def test_metric_default_for_missing_key(self) -> None:
        angle = get_encoding_profile("angle")
        assert angle.metric("nonexistent_metric") is None
        assert angle.metric("nonexistent_metric", default=-1.0) == -1.0

    def test_metric_default_for_none_value(self) -> None:
        # angle has no entanglement_capability (non-entangling) -> None in data.
        angle = get_encoding_profile("angle")
        assert angle.metrics.get("entanglement_capability") is None
        assert angle.metric("entanglement_capability", default=0.0) == 0.0


# =========================================================================
# get_encoding_profile lookup
# =========================================================================


class TestGetEncodingProfile:
    """Lookup by canonical name, alias, display name, and error handling."""

    def test_canonical_name(self) -> None:
        assert get_encoding_profile("iqp").name == "iqp"

    @pytest.mark.parametrize(
        "alias,canonical",
        [
            ("qaoa_encoding", "qaoa"),
            ("hamiltonian_encoding", "hamiltonian"),
            ("trainable_encoding", "trainable"),
        ],
    )
    def test_dataset_alias_normalised(self, alias: str, canonical: str) -> None:
        assert get_encoding_profile(alias).name == canonical

    @pytest.mark.parametrize(
        "display,canonical",
        [
            ("AngleEncoding", "angle"),
            ("QAOAEncoding", "qaoa"),
            ("IQPEncoding", "iqp"),
        ],
    )
    def test_display_name_lookup(self, display: str, canonical: str) -> None:
        assert get_encoding_profile(display).name == canonical

    def test_case_insensitive_and_trimmed(self) -> None:
        assert get_encoding_profile("  IQP  ").name == "iqp"
        assert get_encoding_profile("AnGlE").name == "angle"

    def test_unknown_raises_keyerror(self) -> None:
        with pytest.raises(KeyError, match="Unknown encoding"):
            get_encoding_profile("not_a_real_encoding")

    def test_every_canonical_name_resolvable(self) -> None:
        for name in EXPECTED_CANONICAL_NAMES:
            assert get_encoding_profile(name).name == name


# =========================================================================
# list_profiles / available_encodings
# =========================================================================


class TestListProfiles:
    """Completeness and ordering of the profile collection."""

    def test_sixteen_profiles(self) -> None:
        assert len(list_profiles()) == EXPECTED_N_ENCODINGS

    def test_ranked_best_first_and_contiguous(self) -> None:
        ranks = [p.rank for p in list_profiles()]
        assert ranks == list(range(1, EXPECTED_N_ENCODINGS + 1))

    def test_rank_one_is_angle(self) -> None:
        assert list_profiles()[0].name == "angle"

    def test_names_match_expected_canonical_set(self) -> None:
        assert {p.name for p in list_profiles()} == EXPECTED_CANONICAL_NAMES

    def test_available_encodings_sorted_and_complete(self) -> None:
        names = available_encodings()
        assert names == sorted(EXPECTED_CANONICAL_NAMES)

    def test_returned_list_is_a_copy(self) -> None:
        first = list_profiles()
        first.clear()
        assert len(list_profiles()) == EXPECTED_N_ENCODINGS


# =========================================================================
# list_metrics
# =========================================================================


class TestListMetrics:
    """Scalar metric key inventory."""

    def test_expected_scalar_metrics(self) -> None:
        assert list_metrics() == [
            "depth",
            "expressibility",
            "entanglement_capability",
            "trainability_estimate",
            "noise_resilience",
            "vqc_accuracy",
            "kernel_accuracy",
            "kernel_target_alignment",
            "kernel_target_alignment_reference",
            "vqc_accuracy_reference",
            "kernel_accuracy_reference",
            "expressibility_reference",
            "entanglement_capability_reference",
            "trainability_estimate_reference",
            "noise_resilience_reference",
        ]

    def test_ci_keys_excluded_from_scalar_metrics(self) -> None:
        # CI pairs exist in the data but are not single sortable scalars.
        assert "vqc_ci" not in list_metrics()
        assert "kernel_ci" not in list_metrics()
        assert get_encoding_profile("angle").metrics.get("vqc_ci") is not None


# =========================================================================
# rank_encodings
# =========================================================================


class TestRankEncodings:
    """Ordering, direction defaults, limiting, and validation."""

    def test_default_by_score_descending(self) -> None:
        ranked = rank_encodings()
        scores = [p.score for p in ranked]
        assert scores == sorted(scores, reverse=True)
        assert ranked[0].name == "angle"

    def test_by_rank_ascending(self) -> None:
        ranked = rank_encodings(by="rank")
        assert [p.rank for p in ranked] == list(range(1, EXPECTED_N_ENCODINGS + 1))

    def test_metric_default_descending(self) -> None:
        ranked = rank_encodings(by="kernel_accuracy")
        values = [p.metric("kernel_accuracy") for p in ranked]
        assert values == sorted(values, reverse=True)
        assert ranked[0].name == "cyclic_equivariant"

    def test_depth_defaults_ascending(self) -> None:
        ranked = rank_encodings(by="depth")
        depths = [p.metric("depth") for p in ranked]
        assert depths == sorted(depths)
        assert depths[0] == 1  # shallowest circuits first

    def test_ascending_override(self) -> None:
        asc = rank_encodings(by="kernel_accuracy", ascending=True)
        values = [p.metric("kernel_accuracy") for p in asc]
        assert values == sorted(values)

    def test_limit(self) -> None:
        top3 = rank_encodings(by="kernel_accuracy", limit=3)
        assert len(top3) == 3
        assert [p.name for p in top3] == ["cyclic_equivariant", "qaoa", "hamiltonian"]

    def test_limit_zero(self) -> None:
        assert rank_encodings(limit=0) == []

    def test_none_values_filtered_out(self) -> None:
        # expressibility is undefined (None) for amplitude and basis.
        ranked = rank_encodings(by="expressibility")
        names = {p.name for p in ranked}
        assert len(ranked) == EXPECTED_N_ENCODINGS - 2
        assert "amplitude" not in names
        assert "basis" not in names

    def test_invalid_key_raises(self) -> None:
        with pytest.raises(ValueError, match="Cannot rank by"):
            rank_encodings(by="not_a_metric")

    def test_negative_limit_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            rank_encodings(limit=-1)


# =========================================================================
# pareto_front
# =========================================================================


class TestParetoFront:
    """Pareto-optimal set content and properties."""

    def test_pareto_membership(self) -> None:
        assert {p.name for p in pareto_front()} == EXPECTED_PARETO

    def test_all_marked_pareto(self) -> None:
        assert all(p.is_pareto for p in pareto_front())

    def test_pareto_is_rank_ordered(self) -> None:
        ranks = [p.rank for p in pareto_front()]
        assert ranks == sorted(ranks)

    def test_non_pareto_excluded(self) -> None:
        assert "zz_feature_map" not in {p.name for p in pareto_front()}


# =========================================================================
# hypothesis_verdicts
# =========================================================================


class TestHypothesisVerdicts:
    """Pre-registered hypothesis outcomes."""

    def test_seven_hypotheses(self) -> None:
        verdicts = hypothesis_verdicts()
        assert set(verdicts) == {"H1", "H2", "H3", "H4", "H5", "H6", "H7"}

    def test_published_verdicts(self) -> None:
        assert {name: v["verdict"] for name, v in hypothesis_verdicts().items()} == {
            "H1": "inconclusive",
            "H2": "inconclusive",
            "H3": "inconclusive",
            "H4": "supported",
            "H5": "supported",
            "H6": "supported",
            "H7": "supported",
        }

    @pytest.mark.parametrize("name", ["H1", "H2"])
    def test_a_test_that_is_not_significant_is_published_as_inconclusive(
        self, name: str
    ) -> None:
        verdict = hypothesis_verdicts()[name]
        assert "not" in verdict["evidence"]
        assert verdict["confidence"] == "low"

    def test_each_verdict_has_required_fields(self) -> None:
        for name, verdict in hypothesis_verdicts().items():
            assert "verdict" in verdict, name
            assert "confidence" in verdict, name
            assert "evidence" in verdict, name

    def test_returns_independent_deep_copy(self) -> None:
        first = hypothesis_verdicts()
        first["H1"]["verdict"] = "MUTATED"
        assert hypothesis_verdicts()["H1"]["verdict"] == "inconclusive"


# =========================================================================
# atlas_metadata
# =========================================================================


class TestAtlasMetadata:
    """Provenance and summary metadata."""

    def test_core_fields(self) -> None:
        md = atlas_metadata()
        assert md["schema_version"] == "1.1"
        assert md["n_encodings"] == EXPECTED_N_ENCODINGS
        assert md["n_pareto_optimal"] == len(EXPECTED_PARETO)

    def test_objective_names(self) -> None:
        assert atlas_metadata()["objective_names"] == [
            "accuracy",
            "inv_depth",
            "trainability",
            "noise_resilience",
        ]

    def test_source_mentions_experiments(self) -> None:
        assert "experiments/" in atlas_metadata()["source"]

    def test_returns_independent_deep_copy(self) -> None:
        md = atlas_metadata()
        md["stage_counts"].clear()
        assert atlas_metadata()["stage_counts"]  # still populated


# =========================================================================
# Cross-system consistency
# =========================================================================


class TestCrossSystemConsistency:
    """The atlas vocabulary must align with the rest of the package."""

    def test_canonical_names_match_recommender_rules(self) -> None:
        from encoding_atlas.guide.rules import ENCODING_RULES

        assert {p.name for p in list_profiles()} == set(ENCODING_RULES.keys())

    def test_canonical_names_registered_in_registry(self) -> None:
        from encoding_atlas.core.registry import list_encodings

        registry_names = set(list_encodings())
        for name in available_encodings():
            assert name in registry_names, f"{name} not in encoding registry"

    def test_atlas_exposed_on_package(self) -> None:
        import encoding_atlas

        assert hasattr(encoding_atlas, "atlas")
        assert encoding_atlas.atlas.get_encoding_profile("angle").rank == 1


# =========================================================================
# Kernel-target alignment column
# =========================================================================


class TestKernelTargetAlignmentColumn:
    """The benchmark's *validated* predictor, carried into the shipped atlas.

    Expressibility (which the study refutes) was already queryable; alignment
    (which it validates) was measured but dropped during consolidation. These
    tests pin both the presence of the column and the claim it encodes.
    """

    def test_present_for_every_encoding(self) -> None:
        for profile in list_profiles():
            value = profile.metrics["kernel_target_alignment"]
            assert value is not None, profile.name
            assert -1.0 <= value <= 1.0

    def test_is_rankable(self) -> None:
        ranked = rank_encodings(by="kernel_target_alignment")
        assert len(ranked) == EXPECTED_N_ENCODINGS
        values = [p.metric("kernel_target_alignment") for p in ranked]
        assert values == sorted(values, reverse=True)  # higher is better

    def test_predicts_kernel_accuracy_better_than_expressibility(self) -> None:
        """The paper's headline pair of results, reproduced from the atlas.

        At one shared feature range ([0, 2π]), alignment tracks accuracy and
        expressibility is negatively associated with it. This is the reason
        the column exists.
        """
        from scipy.stats import spearmanr

        profiles = list_profiles()
        alignment = [p.metric("kernel_target_alignment_reference") for p in profiles]
        accuracy = [p.metric("kernel_accuracy_reference") for p in profiles]
        rho_alignment, p_alignment = spearmanr(alignment, accuracy)

        with_expr = [
            p for p in profiles if p.metrics.get("expressibility_reference") is not None
        ]
        rho_expr, _ = spearmanr(
            [p.metric("expressibility_reference") for p in with_expr],
            [p.metric("kernel_accuracy_reference") for p in with_expr],
        )

        assert rho_alignment > 0.85 and p_alignment < 0.001
        assert rho_expr < 0.0
        assert rho_alignment > abs(rho_expr)

    def test_alignment_ranks_encodings_less_well_once_ranges_are_selected(self) -> None:
        """With each encoding at its selected range, accuracies compress and
        alignment no longer orders the encodings: much of its predictive power
        at a fixed range lies in recognising ranges that fail."""
        from scipy.stats import spearmanr

        profiles = list_profiles()
        fixed, _ = spearmanr(
            [p.metric("kernel_target_alignment_reference") for p in profiles],
            [p.metric("kernel_accuracy_reference") for p in profiles],
        )
        selected, _ = spearmanr(
            [p.metric("kernel_target_alignment") for p in profiles],
            [p.metric("kernel_accuracy") for p in profiles],
        )
        assert selected < 0.5 < fixed

    def test_matches_the_raw_stage_measurement(self) -> None:
        """The column is an aggregate of measured values, not a re-derivation.

        Recomputes the mean over (configuration, dataset) pairs straight from
        the Stage 6b output and requires an exact match — the same rule the
        ``kernel_accuracy`` column uses.
        """
        import json
        import pathlib

        raw_path = pathlib.Path("experiments/results/raw/stage6b_kernel/summary.json")
        if not raw_path.exists():  # pragma: no cover - raw data not packaged
            pytest.skip("raw stage6b output not available")

        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for entry in raw["results"]:
            if entry.get("status") != "success":
                continue
            name = entry["encoding_name"]
            for ds in entry["result"]["datasets"].values():
                if ds.get("status") != "success":
                    continue
                value = ds.get("centered_kernel_target_alignment")
                if value is None:
                    continue
                sums[name] = sums.get(name, 0.0) + float(value)
                counts[name] = counts.get(name, 0) + 1

        for name, total in sums.items():
            profile = get_encoding_profile(name)
            assert profile.metric("kernel_target_alignment") == pytest.approx(
                total / counts[name]
            )

    def test_orders_the_haar_floor_encodings_last(self) -> None:
        """At [0, 2π], the range the concentration scan measured, encodings
        whose kernels concentrate score lowest on alignment."""
        from encoding_atlas.atlas import concentrated_encodings

        ranked = [
            p.name for p in rank_encodings(by="kernel_target_alignment_reference")
        ]
        for profile in concentrated_encodings():
            assert ranked.index(profile.name) >= 10, profile.name


# =============================================================================
# Feature ranges
# =============================================================================


class TestFeatureRanges:
    """The benchmark selects each encoding's feature range by nested
    cross-validation; the atlas records the range and the protocol."""

    def _candidates(self) -> list[tuple[float, float]]:
        protocol = atlas_metadata()["feature_range_protocol"]
        return [tuple(r) for r in protocol["candidate_ranges"]]

    def test_protocol(self) -> None:
        import math

        from encoding_atlas.analysis import DEFAULT_FEATURE_RANGES

        protocol = atlas_metadata()["feature_range_protocol"]
        assert self._candidates() == [tuple(r) for r in DEFAULT_FEATURE_RANGES]
        assert tuple(protocol["reference_range"]) == pytest.approx((0.0, 2 * math.pi))
        assert protocol["n_outer_folds"] == 5
        assert protocol["n_inner_folds"] == 3
        assert "inner" in protocol["selection"] and "wider" in protocol["selection"]
        assert "training rows" in protocol["preprocessing"]

    def test_every_profile_records_its_ranges(self) -> None:
        candidates = self._candidates()
        for profile in list_profiles():
            assert profile.feature_range in candidates, profile.name
            assert profile.kernel_feature_range in candidates, profile.name
            assert all(isinstance(v, float) for v in profile.feature_range)

    def test_reference_metrics_are_complete(self) -> None:
        for profile in list_profiles():
            for key in (
                "vqc_accuracy_reference",
                "kernel_accuracy_reference",
                "kernel_target_alignment_reference",
                "trainability_estimate_reference",
            ):
                assert profile.metric(key) is not None, (profile.name, key)

    def test_headline_equals_reference_at_the_reference_range(self) -> None:
        """Where the operating range is [0, 2π], both columns are one measurement."""
        import math

        at_reference = [
            p
            for p in list_profiles()
            if p.feature_range == pytest.approx((0.0, 2 * math.pi))
        ]
        assert at_reference
        for profile in at_reference:
            for metric in (
                "expressibility",
                "entanglement_capability",
                "trainability_estimate",
            ):
                assert profile.metrics.get(metric) == profile.metrics.get(
                    f"{metric}_reference"
                )

    def test_noise_is_compared_at_the_reference_range(self) -> None:
        """Noise resilience is a ratio of capped expressibilities that degenerates
        at narrow ranges, so the atlas compares it at [0, 2π] for everyone."""
        for profile in list_profiles():
            assert profile.metrics.get("noise_resilience") == profile.metrics.get(
                "noise_resilience_reference"
            )

    def test_selection_raised_accuracy(self) -> None:
        """Selecting from a grid that contains [0, 2π] can only lose by chance;
        on average across the atlas it gains substantially."""
        profiles = list_profiles()
        gains = [
            p.metric("kernel_accuracy") - p.metric("kernel_accuracy_reference")
            for p in profiles
        ]
        assert sum(gains) / len(gains) > 0.05
        assert min(gains) > -0.02


class TestAgainstRawStageOutput:
    """Recomputed independently from the raw pipeline output when it is present
    (it is not packaged, so this skips in CI like the other raw-data tests)."""

    @staticmethod
    def _raw(stage: str) -> dict:
        import json
        import pathlib

        path = pathlib.Path(f"experiments/results/raw/{stage}/summary.json")
        if not path.exists():  # pragma: no cover - raw data not packaged
            pytest.skip(f"raw {stage} output not available")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_reference_alignment_column(self) -> None:
        import math

        raw = self._raw("stage6b_kernel")
        key = json_key((0.0, 2 * math.pi))
        sums: dict[str, list[float]] = {}
        for entry in raw["results"]:
            for ds in entry["result"]["datasets"].values():
                value = (
                    (ds.get("range_sensitivity") or {})
                    .get(key, {})
                    .get("centered_kernel_target_alignment")
                )
                if ds.get("status") == "success" and value is not None:
                    sums.setdefault(entry["encoding_name"], []).append(float(value))
        assert len(sums) == EXPECTED_N_ENCODINGS
        for name, values in sums.items():
            assert get_encoding_profile(name).metric(
                "kernel_target_alignment_reference"
            ) == pytest.approx(sum(values) / len(values))

    def test_feature_range_is_the_most_selected_range(self) -> None:
        """The headline circuit (4 features; SO(2): 2) selected it most often in
        Stage 6a, ties going to the wider range."""
        import json

        raw = self._raw("stage6a_vqc")
        for profile in list_profiles():
            width = 2 if profile.name == "so2_equivariant" else 4
            counts: dict[tuple[float, float], int] = {}
            for entry in raw["results"]:
                if entry["encoding_name"].startswith("classical_"):
                    continue
                if get_encoding_profile(entry["encoding_name"]).name != profile.name:
                    continue
                if entry["encoding_params"].get("n_features") != width:
                    continue
                for ds in entry["result"]["datasets"].values():
                    for key, n in (ds.get("selected_range_counts") or {}).items():
                        r = tuple(float(v) for v in json.loads(key))
                        counts[r] = counts.get(r, 0) + int(n)
            modal = max(counts, key=lambda r: (counts[r], r[1] - r[0], r[1]))
            assert profile.feature_range == modal, profile.name


def json_key(feature_range: tuple[float, float]) -> str:
    """The pipeline's canonical range key: JSON of the float pair."""
    import json

    return json.dumps([float(feature_range[0]), float(feature_range[1])])
