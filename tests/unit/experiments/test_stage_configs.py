"""The tracked stage configurations measure the circuits the atlas reports.

The atlas attributes every per-encoding metric to the circuit Stages 6a/6b
benchmarked. That attribution is only possible if each analysis stage
actually measured that circuit. Two did not: Stage 5b measured
``AngleEncoding(reps=2)`` and Stage 2 ``DataReuploading(n_layers=3)``, while
the benchmark ran ``reps=1`` and ``n_layers=2``. These tests read the
committed configs (no pipeline output needed) so such a gap fails CI.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from experiments.config import load_config
from experiments.tradeoff import DEFAULT_N_FEATURES, WIDTH_PARAM, config_key

CONFIGS = Path("experiments/configs")

#: Stages whose per-encoding values the atlas reports.
ANALYSIS_STAGES = (
    "stage1_resources.json",
    "stage2_simulability.json",
    "stage3_expressibility.json",
    "stage4_entanglement.json",
    "stage5_trainability.json",
    "stage5b_noise.json",
)

pytestmark = pytest.mark.skipif(
    not CONFIGS.is_dir(), reason="experiments/configs not available"
)


def _benchmark_families() -> dict[str, str]:
    families: dict[str, set[str]] = {}
    for stage in ("stage6a_vqc.json", "stage6b_kernel.json"):
        for spec in load_config(str(CONFIGS / stage)).encoding_specs:
            families.setdefault(spec.name, set()).add(
                config_key(spec.name, spec.params, drop=(WIDTH_PARAM,))
            )
    assert all(len(keys) == 1 for keys in families.values()), families
    return {name: next(iter(keys)) for name, keys in families.items()}


def _headline_width(name: str) -> int:
    return 2 if name == "so2_equivariant" else DEFAULT_N_FEATURES


def test_vqc_and_kernel_benchmark_the_same_circuits() -> None:
    assert len(_benchmark_families()) == 16


@pytest.mark.parametrize("stage", ANALYSIS_STAGES)
def test_each_stage_measures_the_benchmarked_circuit(stage: str) -> None:
    families = _benchmark_families()
    specs = load_config(str(CONFIGS / stage)).encoding_specs
    measured: dict[str, set[str]] = {}
    for spec in specs:
        if spec.params.get(WIDTH_PARAM, DEFAULT_N_FEATURES) == _headline_width(
            spec.name
        ):
            measured.setdefault(spec.name, set()).add(
                config_key(spec.name, spec.params, drop=(WIDTH_PARAM,))
            )

    missing = sorted(
        name
        for name in {spec.name for spec in specs}
        if families.get(name) not in measured.get(name, set())
    )
    assert not missing, (
        f"{stage} lists these encodings but never measures their benchmarked "
        f"circuit at the headline width: {missing}"
    )


def test_stage5_measures_the_stage6a_classifier() -> None:
    """Trainability must describe the model whose accuracy is reported."""
    stage5 = json.loads(
        (CONFIGS / "stage5_trainability.json").read_text(encoding="utf-8")
    )
    stage6a = json.loads((CONFIGS / "stage6a_vqc.json").read_text(encoding="utf-8"))
    params = stage5["analysis_params"]
    # ``None`` is one layer per qubit, the only choice that reads out all of
    # them at every width the two stages measure.
    assert params["n_var_layers"] is None
    assert stage6a["analysis_params"]["vqc_params"]["n_var_layers"] is None
    assert params["observable"] == "pauli_z"  # the classifier reads out <Z_0>


def test_stage5_matches_the_estimator_defaults() -> None:
    """``profile_encoding``/``compare_to_atlas`` call the estimator with its
    defaults and claim to share the atlas's definition; that holds only while
    Stage 5 uses those same defaults."""
    from encoding_atlas.analysis import estimate_trainability

    defaults = {
        name: p.default
        for name, p in inspect.signature(estimate_trainability).parameters.items()
    }
    params = json.loads(
        (CONFIGS / "stage5_trainability.json").read_text(encoding="utf-8")
    )["analysis_params"]
    assert params["observable"] == defaults["observable"]
    assert params["n_var_layers"] == defaults["n_var_layers"]
    assert tuple(params["input_range"]) == pytest.approx(defaults["input_range"])
    assert params["n_samples"] == defaults["n_samples"]


# =============================================================================
# Feature ranges
# =============================================================================

#: Stages whose analysis samples an input range (see experiments.config).
RANGE_AWARE_STAGE_FILES = (
    "stage3_expressibility.json",
    "stage4_entanglement.json",
    "stage5_trainability.json",
    "stage5b_noise.json",
)


def _candidate_ranges() -> tuple[tuple[float, float], ...]:
    from experiments.nested_cv import normalize_feature_ranges

    grids = {
        normalize_feature_ranges(
            json.loads((CONFIGS / stage).read_text(encoding="utf-8"))[
                "analysis_params"
            ]["feature_ranges"]
        )
        for stage in ("stage6a_vqc.json", "stage6b_kernel.json")
    }
    assert len(grids) == 1, "Stages 6a and 6b must select from the same ranges"
    return grids.pop()


def test_classification_stages_share_one_protocol() -> None:
    from experiments.nested_cv import DEFAULT_FEATURE_RANGES, REFERENCE_RANGE

    assert _candidate_ranges() == DEFAULT_FEATURE_RANGES
    assert REFERENCE_RANGE in _candidate_ranges()
    folds = {
        (params["n_folds"], params["n_inner_folds"])
        for params in (
            json.loads((CONFIGS / stage).read_text(encoding="utf-8"))["analysis_params"]
            for stage in ("stage6a_vqc.json", "stage6b_kernel.json")
        )
    }
    assert folds == {(5, 3)}


@pytest.mark.parametrize("stage", RANGE_AWARE_STAGE_FILES)
def test_benchmarked_family_is_measured_at_every_candidate_range(stage: str) -> None:
    """Stage 7 reads each property at the range Stage 6a selected; it can only
    do so if the stage measured the benchmarked circuit at every candidate,
    at every width it measures that circuit at all."""
    from experiments.nested_cv import normalize_feature_range

    families = _benchmark_families()
    config = load_config(str(CONFIGS / stage))
    default = normalize_feature_range(config.analysis_params["input_range"])
    measured: dict[tuple[str, int], set[tuple[float, float]]] = {}
    for spec in config.encoding_specs:
        if families.get(spec.name) != config_key(
            spec.name, spec.params, drop=(WIDTH_PARAM,)
        ):
            continue
        width = spec.params.get(WIDTH_PARAM, DEFAULT_N_FEATURES)
        measured.setdefault((spec.name, width), set()).add(spec.input_range or default)
    assert measured, f"{stage} measures no benchmarked circuit"
    incomplete = {
        key: sorted(set(_candidate_ranges()) - ranges)
        for key, ranges in measured.items()
        if not set(_candidate_ranges()) <= ranges
    }
    assert not incomplete, f"{stage} misses candidate ranges: {incomplete}"


@pytest.mark.parametrize("stage", RANGE_AWARE_STAGE_FILES)
def test_no_circuit_is_measured_twice_at_one_range(stage: str) -> None:
    """Two records of one circuit at one range would make Stage 7's join
    ambiguous (it raises on conflicting duplicates)."""
    config = load_config(str(CONFIGS / stage))
    seen: set[tuple[str, str, tuple[float, float] | None]] = set()
    for spec in config.encoding_specs:
        # config_key identifies a configuration *within* one encoding.
        key = (spec.name, config_key(spec.name, spec.params), spec.input_range)
        assert (
            key not in seen
        ), f"{stage} measures {spec.name} {spec.params} twice at {spec.input_range}"
        seen.add(key)


@pytest.mark.parametrize("stage", RANGE_AWARE_STAGE_FILES)
def test_range_sweeps_keep_the_original_task_seeds(stage: str) -> None:
    """Range-swept tasks come after every default-range task, so adding them
    did not move any existing task (and with it its seed)."""
    specs = load_config(str(CONFIGS / stage)).encoding_specs
    first_ranged = next(i for i, s in enumerate(specs) if s.input_range is not None)
    assert all(s.input_range is not None for s in specs[first_ranged:])


# =============================================================================
# Reproducibility of randomly initialised encodings
# =============================================================================

ALL_STAGE_FILES = (
    *ANALYSIS_STAGES,
    "stage6a_vqc.json",
    "stage6b_kernel.json",
)


def _seeded_encodings() -> set[str]:
    """Registry names whose constructor draws random parameters from ``seed``."""
    import encoding_atlas  # noqa: F401 - populates the registry
    from encoding_atlas.core.registry import _ENCODING_REGISTRY

    return {
        name
        for name, cls in _ENCODING_REGISTRY.items()
        if "seed" in inspect.signature(cls.__init__).parameters
    }


@pytest.mark.parametrize("stage", ALL_STAGE_FILES)
def test_randomly_initialised_encodings_are_seeded(stage: str) -> None:
    """An unseeded TrainableEncoding draws its weights from system entropy, so
    every stage — and every re-run — would measure a different circuit."""
    from encoding_atlas.guide._candidates import BENCHMARK_PARAMS

    seeded = _seeded_encodings()
    assert "trainable_encoding" in seeded
    for spec in load_config(str(CONFIGS / stage)).encoding_specs:
        if spec.name not in seeded:
            continue
        seed = spec.params.get("seed")
        assert isinstance(seed, int) and not isinstance(
            seed, bool
        ), f"{stage}: {spec.name} {spec.params} has no explicit integer seed"
        assert seed == BENCHMARK_PARAMS[spec.name]["seed"], (
            f"{stage}: {spec.name} uses seed {seed}, the guide and scans use "
            f"{BENCHMARK_PARAMS[spec.name]['seed']}"
        )


@pytest.mark.parametrize("stage", ALL_STAGE_FILES)
def test_every_task_can_be_run(stage: str) -> None:
    """Every listed configuration constructs, and the entanglement stage never
    lists a single-qubit circuit, for which entanglement is undefined."""
    from encoding_atlas import get_encoding

    for spec in load_config(str(CONFIGS / stage)).encoding_specs:
        encoding = get_encoding(spec.name, **spec.params)
        if stage == "stage4_entanglement.json":
            assert encoding.n_qubits >= 2, f"{spec.name} {spec.params} has one qubit"
