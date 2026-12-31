"""Encoding recommendation system.

Provides a two-phase recommendation pipeline:

1. **Hard filter** — structurally impossible encodings are eliminated
   (wrong data type, wrong feature count, missing symmetry, etc.).
2. **Soft scoring** — remaining candidates are scored based on how well
   they match the user's priority, problem structure, hardware target,
   and other preferences.  The highest-scoring encoding becomes the
   primary recommendation; the next three become alternatives.

All new parameters introduced after ``priority`` are keyword-only with
backward-compatible defaults so that existing callers are not broken.

Scoring categories:

1. **Hard-precondition bonuses** — data type, symmetry, feature count,
   trainable match (structural guardrails that dominate routing).
2. **Binary / discrete penalty** — non-binary encodings on binary data.
3. **Empirical priority match** — the user's stated priority is scored by the
   *measured* benchmark axis (accuracy, trainability, speed, noise resilience)
   from :mod:`encoding_atlas.atlas`, normalised across encodings, for up to 8
   features — the widest circuits the atlas characterises; wider problems are
   scored by the rule base alone, without extrapolated evidence. This replaces
   the former hand-tuned priority tags and feature-count accuracy defaults.
   The benchmark selects each encoding's feature range by nested
   cross-validation, so measured accuracy is accuracy *at a range*; every
   :class:`Recommendation` reports that range (``feature_range``), without
   which the evidence could not be reproduced.
4. **Problem structure** — domain-specific encodings.
5. **Feature interactions** — custom interaction structures.
6. **Task matching** — classification vs regression suitability.
7. **Hardware suitability** — NISQ bonus, deep-circuit penalty,
   ``avoid_when`` penalty.
8. **Feature count** — qubit efficiency (logarithmic scaling, small-feature).
9. **Sample count** — simulability for tiny datasets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from encoding_atlas.analysis.scaling import format_feature_range
from encoding_atlas.atlas import get_encoding_profile
from encoding_atlas.guide._evidence import evidence_score
from encoding_atlas.guide.rules import (
    ENCODING_RULES,
    VALID_DATA_TYPES,
    VALID_FEATURE_INTERACTIONS,
    VALID_PRIORITIES,
    VALID_PROBLEM_STRUCTURES,
    VALID_SYMMETRIES,
    VALID_TASKS,
    EncodingRule,
    _passes_hard_constraints,
)

# ---------------------------------------------------------------------------
# Public data structure
# ---------------------------------------------------------------------------


@dataclass
class Recommendation:
    """Encoding recommendation result.

    Attributes
    ----------
    encoding_name : str
        Canonical name of the recommended encoding (matches registry keys).
    explanation : str
        Human-readable rationale for the recommendation.
    alternatives : list[str]
        Up to three runner-up encoding names, ranked by score.
    confidence : float
        Confidence in the recommendation, in ``[0, 1]``.
    scale_warning : str or None
        Set when the recommended encoding's fidelity kernel is measured to sit
        at the Haar floor at this feature count — meaning a quantum-kernel
        method built on it has no geometry left to learn from, and the shot
        cost per kernel entry grows exponentially with circuit width. ``None``
        when no such warning applies. Kept out of ``explanation`` so callers
        that format the rationale are unaffected; see
        :mod:`encoding_atlas.atlas.concentration` for the underlying scan,
        which was measured at the reference range ``[0, 2π]``.
    feature_range : tuple of float or None
        The interval ``(low, high)`` to min-max scale features into: the
        range at which the recommended encoding achieved its best benchmark
        accuracy (with whichever of the VQC and the quantum kernel scored
        higher — the accuracy the recommendation's evidence rests on). The
        benchmark selected it by nested cross-validation; scaling elsewhere
        can cost far more accuracy than changing the encoding would (see
        :func:`encoding_atlas.atlas.scaling_sensitive_encodings`). ``None``
        if the atlas records no range for the encoding.
    """

    encoding_name: str
    explanation: str
    alternatives: list[str]
    confidence: float
    scale_warning: str | None = None
    feature_range: tuple[float, float] | None = None


# ---------------------------------------------------------------------------
# Explanation templates
# ---------------------------------------------------------------------------

_EXPLANATION_TEMPLATES: dict[str, str] = {
    "angle": (
        "Angle encoding provides O(1) depth with simple rotations, "
        "ideal for {reason}"
    ),
    "basis": (
        "Basis encoding directly maps binary/discrete features to "
        "computational basis states"
    ),
    "higher_order_angle": (
        "Higher-order angle encoding captures polynomial feature "
        "interactions (order-k products) without entanglement"
    ),
    "iqp": (
        "IQP encoding creates highly entangled states with provable "
        "classical simulation hardness, well-suited for kernel methods"
    ),
    "zz_feature_map": (
        "ZZ Feature Map provides standard pairwise feature interactions "
        "via (pi-x_i)(pi-x_j) phase encoding for kernel methods"
    ),
    "pauli_feature_map": (
        "Pauli Feature Map enables configurable Pauli-string rotation "
        "structures for custom feature interactions"
    ),
    "data_reuploading": (
        "Data re-uploading achieves universal approximation capability "
        "through repeated data encoding with entanglement layers"
    ),
    "hardware_efficient": (
        "Hardware-efficient encoding minimises gate decomposition "
        "overhead on real quantum devices"
    ),
    "amplitude": (
        "Amplitude encoding provides exponential compression "
        "({n_qubits} qubits for {n_features} features); it normalises each "
        "sample, so the overall scale of the features is lost"
    ),
    "qaoa": (
        "QAOA-inspired encoding uses cost-mixer layer structure "
        "suited for combinatorial and graph-structured problems"
    ),
    "hamiltonian": (
        "Hamiltonian encoding applies Trotterised time evolution "
        "under a data-dependent Hamiltonian for physics-inspired ML"
    ),
    "trainable": (
        "Trainable encoding interleaves data rotations with learnable "
        "parameter layers for task-specific optimisation"
    ),
    "symmetry_inspired": (
        "Symmetry-inspired encoding provides a heuristic "
        "symmetry-aware inductive bias for the given problem"
    ),
    "so2_equivariant": (
        "SO(2) equivariant encoding guarantees mathematically rigorous "
        "2D rotational equivariance for the 2-feature input"
    ),
    "cyclic_equivariant": (
        "Cyclic equivariant encoding guarantees rigorous Z_n cyclic "
        "shift symmetry with ring-topology circuits"
    ),
    "swap_equivariant": (
        "Swap equivariant encoding guarantees rigorous S_2 pair-swap "
        "symmetry over feature pairs"
    ),
}


# ---------------------------------------------------------------------------
# Scoring weight constants
# ---------------------------------------------------------------------------
# Extracted as named constants to simplify tuning, sensitivity analysis,
# and future empirical calibration.  See the design document for rationale.

# Hard-precondition bonuses — dominate soft heuristics so that specialised
# encodings reliably outrank general-purpose ones.
_W_DATA_TYPE_BONUS: float = 0.50
_W_SYMMETRY_BONUS: float = 0.45
_W_N_FEATURES_BONUS: float = 0.10
_W_TRAINABLE_BONUS: float = 0.40

# Penalty for non-binary encodings when user declares binary/discrete data.
_W_BINARY_PENALTY: float = 0.20

# Empirical priority weight — scales the measured benchmark score (in [0, 1])
# for the user's stated priority.  Sized below the hard-precondition bonuses so
# that structural intents (binary→basis, symmetry→equivariant, trainable, etc.)
# still dominate routing, yet large enough to be the decisive differentiator
# among general-purpose encodings for a given priority.  See
# ``encoding_atlas.guide._evidence`` for how the score is derived from the
# bundled atlas.
_W_EVIDENCE: float = 0.30

# Widest feature count the empirical evidence describes. The accuracy stages
# ran 2-4 features and the widest circuits any bundled scan characterises
# (concentration, trainability) have 8 qubits. Beyond that the evidence would
# be extrapolated from far narrower circuits, so the rule base alone decides —
# where qubit-count scaling, not a few points of 4-qubit accuracy, matters.
_EVIDENCE_MAX_FEATURES: int = 8

# Problem structure bonus for domain-specific encodings.
_W_STRUCTURE_BONUS: float = 0.36

# Feature interaction bonus.
_W_INTERACTION_BONUS: float = 0.35

# Task matching — small bonus for task-relevant encodings.
# Applied only when no domain-specific parameter (problem_structure,
# feature_interactions) is active, to preserve the priority hierarchy.
_W_TASK_BONUS: float = 0.04

# Hardware suitability.
_W_HARDWARE_NISQ_BONUS: float = 0.10
_W_HARDWARE_DEEP_PENALTY: float = 0.15
_W_AVOID_WHEN_PENALTY: float = 0.08

# Feature count suitability.
_W_LOGARITHMIC_BONUS: float = 0.15
_W_SMALL_FEATURE_BONUS: float = 0.03

# Sample count factor.
_W_SMALL_SAMPLE_BONUS: float = 0.03

# ``avoid_when`` tags triggered by real (non-simulator) hardware.
# IQP (full entanglement) is more noise-sensitive than ZZ/Pauli (structured
# entanglement), hence IQP uses "noisy_hardware" while ZZ/Pauli use
# "very_noisy_hardware".  Only the former set triggers automatic penalties;
# "very_noisy_hardware" is only matched via ``get_matching_encodings``.
_HARDWARE_AVOID_TAGS: frozenset[str] = frozenset({"noisy_hardware", "nisq_hardware"})


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

# Maps ML task type to relevant ``best_for`` tags.
_TASK_TAG_MAP: dict[str, list[str]] = {
    "classification": ["kernel_methods"],
    "regression": ["universal_approximation"],
}

# Maps user-facing problem_structure values to relevant ``best_for`` tags.
_STRUCTURE_TAG_MAP: dict[str, list[str]] = {
    "combinatorial": ["combinatorial", "graph_optimization", "qaoa_structure"],
    "physics_simulation": ["physics_simulation", "time_evolution"],
    "time_series": ["periodic_data", "cyclic_symmetry", "time_series"],
}


def _compute_score(
    name: str,
    rules: EncodingRule,
    *,
    n_features: int,
    n_samples: int,
    task: str,
    hardware: str,
    priority: str,
    data_type: str,
    symmetry: str | None,
    trainable: bool,
    problem_structure: str | None,
    feature_interactions: str | None,
) -> float:
    """Compute a suitability score in ``[0, 1]`` for one candidate encoding.

    The score is a weighted sum of bonuses (and penalties) reflecting how
    well the encoding matches the user's stated requirements.  Weights are
    chosen so that *hard-precondition matches* (data type, symmetry, exact
    feature count) dominate, followed by priority/structure matching, then
    softer heuristics for hardware, task, and feature count.

    Parameters
    ----------
    name : str
        Canonical encoding name.
    rules : EncodingRule
        Rule entry for this encoding.
    n_features, n_samples, task, hardware, priority, data_type, symmetry,
    trainable, problem_structure, feature_interactions
        User-provided recommendation parameters.

    Returns
    -------
    float
        Score clamped to ``[0, 1]``.
    """
    score = 0.0

    # --- 1. Hard-precondition bonus (high-confidence signals) ---------------
    if (
        rules["requires_data_type"] is not None
        and data_type in rules["requires_data_type"]
    ):
        score += _W_DATA_TYPE_BONUS

    if (
        rules["requires_symmetry"] is not None
        and symmetry == rules["requires_symmetry"]
    ):
        score += _W_SYMMETRY_BONUS

    if (
        rules["requires_n_features"] is not None
        and n_features == rules["requires_n_features"]
    ):
        score += _W_N_FEATURES_BONUS

    if rules["requires_trainable"] and trainable:
        score += _W_TRAINABLE_BONUS

    # --- 2. Penalty for non-binary encodings on binary/discrete data --------
    if data_type in ("binary", "discrete") and rules["requires_data_type"] is None:
        score -= _W_BINARY_PENALTY

    # --- 3. Empirical priority match ----------------------------------------
    # Score the user's stated priority by the *measured* benchmark axis
    # (accuracy, trainability, speed, noise resilience), normalised across all
    # encodings, instead of by hand-tuned ``best_for`` tags.  This is what makes
    # the recommendation evidence-based. It applies only within the widths the
    # evidence describes (_EVIDENCE_MAX_FEATURES).
    if n_features <= _EVIDENCE_MAX_FEATURES:
        score += _W_EVIDENCE * evidence_score(name, priority)

    # --- 4. Problem structure matching --------------------------------------
    if problem_structure is not None:
        struct_tags = _STRUCTURE_TAG_MAP.get(problem_structure, [])
        if any(t in rules["best_for"] for t in struct_tags):
            score += _W_STRUCTURE_BONUS

    # --- 5. Feature interaction matching ------------------------------------
    if feature_interactions == "polynomial":
        if "polynomial_features" in rules["best_for"]:
            score += _W_INTERACTION_BONUS
    elif feature_interactions == "custom_pauli" and "custom_pauli" in rules["best_for"]:
        score += _W_INTERACTION_BONUS

    # --- 6. Task matching ---------------------------------------------------
    # Applied only when no domain-specific parameter is active, so that
    # problem_structure and feature_interactions take precedence.
    if problem_structure is None and feature_interactions is None:
        task_tags = _TASK_TAG_MAP.get(task, [])
        if any(t in rules["best_for"] for t in task_tags):
            score += _W_TASK_BONUS

    # --- 7. Hardware suitability --------------------------------------------
    if hardware != "simulator":
        if any(
            t in rules["best_for"]
            for t in ("nisq_hardware", "native_gates", "noise_resilience")
        ):
            score += _W_HARDWARE_NISQ_BONUS
        if rules["circuit_depth"] == "deep":
            score -= _W_HARDWARE_DEEP_PENALTY
        # Penalise encodings explicitly marked to avoid noisy hardware.
        if any(t in rules["avoid_when"] for t in _HARDWARE_AVOID_TAGS):
            score -= _W_AVOID_WHEN_PENALTY

    # --- 8. Feature count suitability ---------------------------------------
    if n_features > 8 and rules["qubit_scaling"] == "logarithmic":
        score += _W_LOGARITHMIC_BONUS

    # Small-feature bonus for encodings with an explicit max_features limit.
    if (
        n_features <= 4
        and rules["max_features"] is not None
        and rules["max_features"] >= n_features
    ):
        score += _W_SMALL_FEATURE_BONUS

    # --- 9. Sample count factor ---------------------------------------------
    if n_samples < 100 and rules["simulable"]:
        score += _W_SMALL_SAMPLE_BONUS

    return max(0.0, min(1.0, score))


def _score_to_confidence(score: float) -> float:
    """Map a raw score to a human-interpretable confidence value.

    The mapping is a continuous piecewise-linear function with three bands:

    * ``score >= 0.50`` → high confidence  (0.85 – 0.95)
    * ``0.30 <= score < 0.50`` → medium confidence  (0.65 – 0.85)
    * ``score < 0.30`` → lower confidence  (0.50 – 0.65)

    The function is continuous at both band boundaries:
    ``score = 0.30`` → ``0.65``, ``score = 0.50`` → ``0.85``.

    Parameters
    ----------
    score : float
        Raw suitability score in ``[0, 1]``.

    Returns
    -------
    float
        Confidence value in ``[0.50, 0.95]``.
    """
    if score >= 0.50:
        # High band: 0.85 at score=0.50, 0.95 at score=1.0.
        return min(0.95, 0.85 + (score - 0.50) * 0.20)
    if score >= 0.30:
        # Mid band: 0.65 at score=0.30, 0.85 at score=0.50.
        return 0.65 + (score - 0.30) * 1.00
    # Low band: 0.50 at score=0.0, 0.65 at score=0.30.
    return 0.50 + score * 0.50


def _best_benchmark_accuracy(
    name: str,
) -> tuple[float, str, tuple[float, float] | None] | None:
    """The encoding's best measured accuracy, its model, and its feature range.

    The guide's accuracy evidence is ``max(vqc_accuracy, kernel_accuracy)``
    (see :mod:`encoding_atlas.guide._evidence`); this returns which of the two
    that is and the feature range it was measured at. ``None`` for an
    encoding without a profile or without accuracy.
    """
    try:
        profile = get_encoding_profile(name)
    except KeyError:
        return None
    candidates: list[tuple[float, str, tuple[float, float] | None]] = []
    kernel = profile.metric("kernel_accuracy")
    if kernel is not None:
        candidates.append(
            (float(kernel), "quantum kernel", profile.kernel_feature_range)
        )
    vqc = profile.metric("vqc_accuracy")
    if vqc is not None:
        candidates.append((float(vqc), "VQC", profile.feature_range))
    if not candidates:
        return None
    # max() keeps the first of equal values: the kernel, listed first.
    return max(candidates, key=lambda candidate: candidate[0])


def _evidence_suffix(name: str) -> str:
    """Return a benchmark-grounded suffix (rank, accuracy, range) for an encoding.

    Returns an empty string if the encoding has no bundled atlas profile, so
    the recommender degrades gracefully if the rule base and atlas ever drift.
    """
    try:
        profile = get_encoding_profile(name)
    except KeyError:
        return ""
    best = _best_benchmark_accuracy(name)
    if best is None:
        return f" [benchmark: rank {profile.rank}/16]"
    accuracy, model, feature_range = best
    where = (
        f", features min-max scaled into {format_feature_range(feature_range)}"
        if feature_range is not None
        else ""
    )
    return (
        f" [benchmark: rank {profile.rank}/16; best accuracy {accuracy:.2f} "
        f"with a {model}{where}]"
    )


#: Range the bundled concentration scan was measured at.
_CONCENTRATION_SCAN_RANGE: tuple[float, float] = (0.0, 2.0 * math.pi)


def _scale_warning(
    name: str,
    n_features: int,
    task: str,
    feature_range: tuple[float, float] | None = None,
) -> str | None:
    """Return a kernel-concentration warning for ``name``, or ``None``.

    Fires when the bundled concentration scan measured this encoding's
    fidelity kernel at the Haar floor around ``n_features`` — the regime where
    every pair of distinct inputs looks equally dissimilar, so the kernel
    matrix is the identity up to sampling noise and a kernel method cannot
    generalize from it no matter how many shots are spent.

    Returns ``None`` for regression tasks' variational path and for any
    encoding absent from the scan, so the guide degrades gracefully if the
    rule base and the scan ever drift apart.

    Parameters
    ----------
    name : str
        Canonical encoding name.
    n_features : int
        The user's feature count.
    task : str
        ML task; used only to phrase the consequence.
    feature_range : tuple of float or None
        The range the recommendation advises. The scan was measured at
        ``[0, 2π]``; when the advised range is narrower, the warning says so
        and names that range as the remedy, because sweeping less of each
        rotation period is what keeps a fidelity kernel off the floor.

    Returns
    -------
    str or None
        The warning, or ``None`` if the encoding is clear.
    """
    from encoding_atlas.atlas import get_concentration_profile

    try:
        profile = get_concentration_profile(name)
    except KeyError:
        return None
    if not profile.points or not profile.is_concentrated_at(n_features):
        return None

    point = profile.at_features(n_features)
    horizon = profile.horizon
    reach = f"from {horizon} qubits upward" if horizon is not None else "at this width"
    scan_range = format_feature_range(_CONCENTRATION_SCAN_RANGE)
    warning = (
        f"Kernel concentration: with features scaled into {scan_range}, "
        f"{name}'s fidelity kernel sits at the Haar floor {reach} (measured "
        f"variance ratio {point.concentration_ratio:.2f} at {point.n_qubits} "
        f"qubits, where 1.0 means the kernel is indistinguishable from the "
        f"identity). There, quantum-kernel {task} will not improve with more "
        f"features, and resolving a single kernel entry already needs about "
        f"{point.shots_per_entry:.0f} shots — a cost that grows exponentially "
        f"with circuit width."
    )
    if feature_range is not None and tuple(feature_range) != _CONCENTRATION_SCAN_RANGE:
        return warning + (
            f" Scale features into {format_feature_range(feature_range)} instead, "
            f"the range the benchmark selected for {name}: sweeping less of each "
            f"rotation period is what keeps a fidelity kernel off the floor. The "
            f"scan did not measure that range, so confirm on your own data "
            f"(encoding_atlas.analysis.scan_feature_ranges)."
        )
    return warning + (
        " Prefer an encoding with no measured concentration horizon, or use a "
        "variational (VQC) model instead of a kernel."
    )


def _generate_explanation(
    name: str,
    rules: EncodingRule,
    *,
    priority: str,
    n_features: int,
) -> str:
    """Produce a human-readable, benchmark-grounded explanation.

    The qualitative template is followed by an empirical suffix citing the
    encoding's measured benchmark rank and mean kernel accuracy, so the
    rationale reflects the evidence rather than heuristics alone.

    Parameters
    ----------
    name : str
        Canonical encoding name.
    rules : EncodingRule
        Rule entry (unused currently, reserved for future enrichment).
    priority : str
        User's stated priority (used in some templates).
    n_features : int
        Feature count (used for amplitude encoding qubit calculation).

    Returns
    -------
    str
        Explanation string.
    """
    template = _EXPLANATION_TEMPLATES.get(
        name, f"{name} encoding matches your requirements"
    )
    n_qubits = (
        max(1, math.ceil(math.log2(max(n_features, 1)))) if name == "amplitude" else 0
    )
    try:
        base = template.format(
            reason=priority,
            n_features=n_features,
            n_qubits=n_qubits,
        )
    except (KeyError, ValueError, IndexError):
        base = template
    return base + _evidence_suffix(name)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_recommend_inputs(
    *,
    n_features: int,
    n_samples: int,
    task: str,
    hardware: str,
    priority: str,
    data_type: str,
    symmetry: str | None,
    trainable: bool,
    problem_structure: str | None,
    feature_interactions: str | None,
) -> None:
    """Validate ``recommend_encoding`` inputs, raising ``ValueError`` on bad values."""
    if not isinstance(n_features, int) or n_features < 1:
        raise ValueError(f"n_features must be a positive integer, got {n_features!r}")
    if not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")
    if not isinstance(hardware, str) or not hardware:
        raise ValueError(f"hardware must be a non-empty string, got {hardware!r}")
    if not isinstance(trainable, bool):
        raise ValueError(f"trainable must be a bool, got {type(trainable).__name__}")
    if task not in VALID_TASKS:
        raise ValueError(f"task must be one of {sorted(VALID_TASKS)}, got {task!r}")
    if priority not in VALID_PRIORITIES:
        raise ValueError(
            f"priority must be one of {sorted(VALID_PRIORITIES)}, got {priority!r}"
        )
    if data_type not in VALID_DATA_TYPES:
        raise ValueError(
            f"data_type must be one of {sorted(VALID_DATA_TYPES)}, got {data_type!r}"
        )
    if symmetry is not None and symmetry not in VALID_SYMMETRIES:
        raise ValueError(
            f"symmetry must be one of {sorted(VALID_SYMMETRIES)} or None, "
            f"got {symmetry!r}"
        )
    if (
        problem_structure is not None
        and problem_structure not in VALID_PROBLEM_STRUCTURES
    ):
        raise ValueError(
            f"problem_structure must be one of "
            f"{sorted(VALID_PROBLEM_STRUCTURES)} or None, "
            f"got {problem_structure!r}"
        )
    if (
        feature_interactions is not None
        and feature_interactions not in VALID_FEATURE_INTERACTIONS
    ):
        raise ValueError(
            f"feature_interactions must be one of "
            f"{sorted(VALID_FEATURE_INTERACTIONS)} or None, "
            f"got {feature_interactions!r}"
        )


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------


def recommend_encoding(
    n_features: int,
    n_samples: int = 500,
    task: Literal["classification", "regression"] = "classification",
    hardware: str = "simulator",
    priority: Literal[
        "accuracy", "trainability", "speed", "noise_resilience"
    ] = "accuracy",
    *,
    data_type: Literal["continuous", "binary", "discrete"] = "continuous",
    symmetry: (
        Literal["rotation", "cyclic", "permutation_pairs", "general"] | None
    ) = None,
    trainable: bool = False,
    problem_structure: (
        Literal["combinatorial", "physics_simulation", "time_series"] | None
    ) = None,
    feature_interactions: Literal["polynomial", "custom_pauli"] | None = None,
) -> Recommendation:
    """Recommend an encoding based on problem characteristics.

    The recommendation is produced in two phases:

    1. **Hard filter** — encodings whose structural preconditions are not
       satisfied (data type, feature count, symmetry, trainability) are
       eliminated.
    2. **Soft scoring** — remaining candidates are scored on priority match,
       problem structure, task type, hardware suitability, and feature count.
       The highest-scoring encoding becomes the primary recommendation.

    Parameters
    ----------
    n_features : int
        Number of input features (must be >= 1).
    n_samples : int
        Number of training samples (default 500, must be >= 1).
    task : {"classification", "regression"}
        Machine learning task type.  Classification boosts kernel-method
        encodings; regression boosts universal-approximation encodings.
    hardware : str
        Target hardware (``"simulator"``, ``"ibm"``, ``"ionq"``, etc.).
    priority : {"accuracy", "trainability", "speed", "noise_resilience"}
        Optimisation priority.
    data_type : {"continuous", "binary", "discrete"}
        Nature of the input features.
    symmetry : {"rotation", "cyclic", "permutation_pairs", "general"} | None
        Known symmetry in the data.  ``None`` means no known symmetry.
    trainable : bool
        Whether the encoding should have learnable parameters.
    problem_structure : {"combinatorial", "physics_simulation", "time_series"} | None
        Domain structure of the problem.
    feature_interactions : {"polynomial", "custom_pauli"} | None
        Desired feature interaction type.

    Returns
    -------
    Recommendation
        The recommended encoding with explanation, alternatives, and
        confidence score.

    Raises
    ------
    ValueError
        If any parameter value is outside its valid set.
    """
    _validate_recommend_inputs(
        n_features=n_features,
        n_samples=n_samples,
        task=task,
        hardware=hardware,
        priority=priority,
        data_type=data_type,
        symmetry=symmetry,
        trainable=trainable,
        problem_structure=problem_structure,
        feature_interactions=feature_interactions,
    )

    # Phase A — hard filter
    candidates: dict[str, EncodingRule] = {}
    for name, rules in ENCODING_RULES.items():
        if _passes_hard_constraints(
            rules,
            n_features=n_features,
            data_type=data_type,
            symmetry=symmetry,
            trainable=trainable,
        ):
            candidates[name] = rules

    # Defensive fallback — unreachable in practice because ``angle`` has no
    # hard constraints, but kept for safety.  Uses ``_score_to_confidence``
    # to remain consistent with the documented confidence range [0.50, 0.95].
    if not candidates:
        return Recommendation(
            encoding_name="angle",
            explanation=(
                "No encoding matches all constraints; angle encoding "
                "is the safest general-purpose fallback"
            ),
            alternatives=[],
            confidence=_score_to_confidence(0.0),
        )

    # Check whether the user's symmetry constraint survived the hard filter.
    # If no candidate natively supports the requested symmetry, we append a
    # note to the explanation so the user understands the fallback.
    _symmetry_note = ""
    if symmetry is not None:
        symmetry_survived = any(
            r["requires_symmetry"] == symmetry for r in candidates.values()
        )
        if not symmetry_survived:
            _symmetry_note = (
                f" Note: no encoding with {symmetry!r} symmetry support "
                f"is compatible with n_features={n_features}; "
                f"falling back to general recommendation."
            )

    # Phase B — score candidates
    scores: dict[str, float] = {}
    for name, rules in candidates.items():
        scores[name] = _compute_score(
            name,
            rules,
            n_features=n_features,
            n_samples=n_samples,
            task=task,
            hardware=hardware,
            priority=priority,
            data_type=data_type,
            symmetry=symmetry,
            trainable=trainable,
            problem_structure=problem_structure,
            feature_interactions=feature_interactions,
        )

    # Rank and select — descending score, alphabetical name for ties.
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_name, best_score = ranked[0]
    alternatives = [name for name, _ in ranked[1:4]]

    confidence = _score_to_confidence(best_score)

    explanation = (
        _generate_explanation(
            best_name,
            candidates[best_name],
            priority=priority,
            n_features=n_features,
        )
        + _symmetry_note
    )

    best_accuracy = _best_benchmark_accuracy(best_name)
    feature_range = best_accuracy[2] if best_accuracy is not None else None
    return Recommendation(
        encoding_name=best_name,
        explanation=explanation,
        alternatives=alternatives,
        confidence=confidence,
        scale_warning=_scale_warning(best_name, n_features, task, feature_range),
        feature_range=feature_range,
    )
