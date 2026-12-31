"""Decision tree for encoding selection.

Provides a deterministic, interpretable encoding selection path based on
user-specified problem characteristics.  The leaves are kept consistent with
the evidence-based :func:`~encoding_atlas.guide.recommender.recommend_encoding`,
so the two tools agree.

The priority and accuracy leaves follow the recommender's evidence-based
choice for a classification task on a simulator — the recommender's defaults —
at every feature count (see :mod:`encoding_atlas.atlas`). Three encodings —
*iqp*, *zz_feature_map*, and *hardware_efficient* — are **not** leaves: with
those defaults the recommender ranks them first for no general-purpose query,
apart from the single-feature case below. On real hardware, which the tree does
not take into account, it ranks *hardware_efficient* first for accuracy up to 8
features, level with *angle* to within the benchmark's uncertainty. They remain
discoverable through :func:`~encoding_atlas.guide.rules.get_matching_encodings`
for callers who want them explicitly (e.g. high-expressibility kernels for
research), and the recommender lists them as alternatives.

Every leaf's evidence was measured at a feature range the benchmark selected
for that encoding; :func:`~encoding_atlas.guide.recommender.recommend_encoding`
reports it as ``Recommendation.feature_range``.

One query differs from the recommender: trainability with a *single* feature.
There the recommender's rule-base bonus for encodings that declare a feature
limit lifts *iqp* just past *angle*, although *angle*'s measured trainability
is higher; on one qubit the tree keeps *angle*.

Decision priority (highest to lowest):

1. **Data type** — binary / discrete data routes to *basis*.
2. **Symmetry** — specific symmetry groups route to the corresponding
   equivariant encoding; ``"general"`` routes to *symmetry_inspired*.
3. **Trainable flag** — explicit opt-in routes to *trainable*.
4. **Problem structure** — combinatorial → *qaoa*,
   physics_simulation → *hamiltonian*, time_series → *data_reuploading*.
5. **Feature interactions** — polynomial → *higher_order_angle*,
   custom_pauli → *pauli_feature_map*.
6. **Priority** (evidence-based) — by feature count. Speed: 2-4 →
   *higher_order_angle* (depth 1 with feature products), 1 or 5-8 → *angle*
   (depth 1, benchmark rank 1). Trainability: 1 → *angle*, 2 →
   *higher_order_angle*, >2 → *amplitude*, whose classifier has the largest
   gradients because it needs only ``ceil(log2(n_features))`` qubits. Noise
   resilience: 1 → *angle*, 2-8 → *higher_order_angle* (the highest measured
   retention). Speed and noise resilience: >8 → *amplitude* (logarithmic qubit
   scaling).
7. **Accuracy** (evidence-based) — ≤8 features → *pauli_feature_map*, whose
   quantum-kernel accuracy, with features scaled into ``[0, π/4]``, is the
   best measured among general-purpose encodings; >8 → *amplitude*
   (logarithmic qubit scaling), beyond the widths the evidence describes.
"""

from __future__ import annotations

from typing import Any, Literal

from encoding_atlas.guide.rules import (
    VALID_DATA_TYPES,
    VALID_FEATURE_INTERACTIONS,
    VALID_PRIORITIES,
    VALID_PROBLEM_STRUCTURES,
    VALID_SYMMETRIES,
)


class EncodingDecisionTree:
    """Decision tree for encoding selection.

    The tree is constructed once on instantiation and can be queried
    repeatedly via :meth:`decide`.  The nested dictionary representation
    is available as the :attr:`tree` attribute for inspection or
    visualisation.
    """

    def __init__(self) -> None:
        self.tree = self._build_tree()

    # -----------------------------------------------------------------
    # Tree structure
    # -----------------------------------------------------------------

    @staticmethod
    def _build_tree() -> dict[str, Any]:
        """Build the decision tree as a nested dictionary.

        Leaf values are encoding canonical names (strings).  Internal
        nodes are dictionaries with ``"question"`` and ``"options"`` keys.
        """
        return {
            "question": "What is your data type?",
            "options": {
                "binary": "basis",
                "discrete": "basis",
                "continuous": {
                    "question": "Does your data have a known symmetry?",
                    "options": {
                        "rotation (2D, n_features=2)": "so2_equivariant",
                        "cyclic": "cyclic_equivariant",
                        "permutation_pairs (even n_features)": "swap_equivariant",
                        "general (heuristic)": "symmetry_inspired",
                        "none": {
                            "question": "Do you want trainable encoding parameters?",
                            "options": {
                                "yes": "trainable",
                                "no": {
                                    "question": "What is the problem structure?",
                                    "options": {
                                        "combinatorial / graph": "qaoa",
                                        "physics simulation": "hamiltonian",
                                        "time_series / periodic": "data_reuploading",
                                        "none / general": {
                                            "question": "Do you need specific feature interactions?",
                                            "options": {
                                                "polynomial (no entanglement)": "higher_order_angle",
                                                "custom Pauli strings": "pauli_feature_map",
                                                "none": {
                                                    "question": "What is your optimisation priority?",
                                                    "options": {
                                                        "speed": {
                                                            "question": "How many features?",
                                                            "options": {
                                                                "one": "angle",
                                                                "few (2-4)": "higher_order_angle",
                                                                "medium (5-8)": "angle",
                                                                "many (> 8)": "amplitude",
                                                            },
                                                        },
                                                        "trainability": {
                                                            "question": "How many features?",
                                                            "options": {
                                                                "one": "angle",
                                                                "two": "higher_order_angle",
                                                                "more (> 2)": "amplitude",
                                                            },
                                                        },
                                                        "noise_resilience": {
                                                            "question": "How many features?",
                                                            "options": {
                                                                "one": "angle",
                                                                "few-to-medium (2-8)": "higher_order_angle",
                                                                "many (> 8)": "amplitude",
                                                            },
                                                        },
                                                        "accuracy": {
                                                            "question": "How many features?",
                                                            "options": {
                                                                "few-to-medium (<= 8)": "pauli_feature_map",
                                                                "many (> 8)": "amplitude",
                                                            },
                                                        },
                                                    },
                                                },
                                            },
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
            },
        }

    # -----------------------------------------------------------------
    # Programmatic decision
    # -----------------------------------------------------------------

    def decide(
        self,
        *,
        data_type: Literal["continuous", "binary", "discrete"] = "continuous",
        n_features: int = 4,
        symmetry: (
            Literal["rotation", "cyclic", "permutation_pairs", "general"] | None
        ) = None,
        trainable: bool = False,
        priority: Literal[
            "accuracy", "speed", "noise_resilience", "trainability"
        ] = "accuracy",
        problem_structure: (
            Literal["combinatorial", "physics_simulation", "time_series"] | None
        ) = None,
        feature_interactions: Literal["polynomial", "custom_pauli"] | None = None,
    ) -> str:
        """Make a deterministic encoding selection based on inputs.

        Parameters
        ----------
        data_type : {"continuous", "binary", "discrete"}
            Input data type (default ``"continuous"``).
        n_features : int
            Number of input features (default 4, must be >= 1).
        symmetry : {"rotation", "cyclic", "permutation_pairs", "general"} | None
            Known symmetry in the data (default ``None``).
        trainable : bool
            Whether learnable parameters are desired (default ``False``).
        priority : {"accuracy", "speed", "noise_resilience", "trainability"}
            Optimisation priority (default ``"accuracy"``).
        problem_structure : {"combinatorial", "physics_simulation", "time_series"} | None
            Domain structure (default ``None``).
        feature_interactions : {"polynomial", "custom_pauli"} | None
            Desired interaction type (default ``None``).

        Returns
        -------
        str
            Canonical encoding name.

        Raises
        ------
        ValueError
            If any parameter value is outside its valid set.
        """
        self._validate_inputs(
            data_type=data_type,
            n_features=n_features,
            symmetry=symmetry,
            trainable=trainable,
            priority=priority,
            problem_structure=problem_structure,
            feature_interactions=feature_interactions,
        )

        # Level 1 — data type
        if data_type in ("binary", "discrete"):
            return "basis"

        # Level 2 — symmetry
        if symmetry == "rotation" and n_features == 2:
            return "so2_equivariant"
        if symmetry == "cyclic":
            return "cyclic_equivariant"
        if symmetry == "permutation_pairs" and n_features % 2 == 0:
            return "swap_equivariant"
        if symmetry == "general":
            return "symmetry_inspired"

        # Level 3 — trainable
        if trainable:
            return "trainable"

        # Level 4 — problem structure
        if problem_structure == "combinatorial":
            return "qaoa"
        if problem_structure == "physics_simulation":
            return "hamiltonian"
        if problem_structure == "time_series":
            return "data_reuploading"

        # Level 5 — feature interactions
        if feature_interactions == "polynomial":
            return "higher_order_angle"
        if feature_interactions == "custom_pauli":
            return "pauli_feature_map"

        # Level 6 — priority (evidence-based; see module docstring).
        if priority in ("speed", "noise_resilience", "trainability"):
            if n_features > (2 if priority == "trainability" else 8):
                return "amplitude"
            if n_features == 1:
                return "angle"
            if priority == "noise_resilience" or n_features <= 4:
                return "higher_order_angle"
            return "angle"

        # Level 7 — accuracy (evidence-based; see module docstring).
        if n_features > 8:
            return "amplitude"
        return "pauli_feature_map"

    # -----------------------------------------------------------------
    # Validation
    # -----------------------------------------------------------------

    @staticmethod
    def _validate_inputs(
        *,
        data_type: str,
        n_features: int,
        symmetry: str | None,
        trainable: bool,
        priority: str,
        problem_structure: str | None,
        feature_interactions: str | None,
    ) -> None:
        """Validate ``decide`` inputs, raising ``ValueError`` on bad values."""
        if not isinstance(n_features, int) or n_features < 1:
            raise ValueError(
                f"n_features must be a positive integer, got {n_features!r}"
            )
        if not isinstance(trainable, bool):
            raise ValueError(
                f"trainable must be a bool, got {type(trainable).__name__}"
            )
        if data_type not in VALID_DATA_TYPES:
            raise ValueError(
                f"data_type must be one of {sorted(VALID_DATA_TYPES)}, "
                f"got {data_type!r}"
            )
        if symmetry is not None and symmetry not in VALID_SYMMETRIES:
            raise ValueError(
                f"symmetry must be one of {sorted(VALID_SYMMETRIES)} or None, "
                f"got {symmetry!r}"
            )
        if priority not in VALID_PRIORITIES:
            raise ValueError(
                f"priority must be one of {sorted(VALID_PRIORITIES)}, "
                f"got {priority!r}"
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
