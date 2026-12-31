"""Stage 5 handler and validator under the classifier-gradient definition."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from encoding_atlas import AngleEncoding, IQPEncoding
from encoding_atlas.analysis import simulate_encoding_statevector
from encoding_atlas.analysis._variational import (
    live_parameter_mask,
    variational_value_and_gradient_batch,
)
from experiments.runner import _handle_trainability
from experiments.validate_stage5_trainability import (
    _validate_light_cone,
    product_state_gradient_variance,
    validate_exact_reference,
    validate_trainability_result,
)


def _config(**analysis_params: Any) -> SimpleNamespace:
    return SimpleNamespace(analysis_params=analysis_params, backend="pennylane")


class TestHandler:
    def test_result_is_json_serialisable_with_provenance(self) -> None:
        result = _handle_trainability(
            IQPEncoding(n_features=3, reps=2), _config(n_samples=12), seed=0
        )
        json.dumps(result)  # raises if any ndarray leaked through
        assert result["observable"] == "pauli_z"
        assert result["n_var_layers"] == 3  # one per qubit
        assert (
            len(result["live_parameter_mask"])
            == len(result["per_parameter_variance"])
            == 9
        )
        assert result["n_live_parameters"] == 6

    def test_config_values_reach_the_estimator(self) -> None:
        result = _handle_trainability(
            AngleEncoding(n_features=2),
            _config(n_samples=12, observable="global_z", n_var_layers=3),
            seed=0,
        )
        assert result["observable"] == "global_z"
        assert result["n_var_layers"] == 3
        assert len(result["per_parameter_variance"]) == 6


def _valid_result(**overrides: Any) -> dict[str, Any]:
    result = {
        "trainability_estimate": 0.7,
        "gradient_variance": 0.3,
        "barren_plateau_risk": "low",
        "per_parameter_variance": [0.1, 0.1, 0.1, 0.1]
        + [0.1, 0.1, 0.1, 1e-33]
        + [0.1, 0.1, 1e-33, 1e-34]
        + [0.1, 1e-33, 1e-34, 1e-35],
        "live_parameter_mask": [
            qubit <= 3 - layer for layer in range(4) for qubit in range(4)
        ],
        "n_live_parameters": 10,
        "n_var_layers": 4,
        "observable": "pauli_z",
        "n_successful_samples": 500,
    }
    result.update(overrides)
    return result


class TestValidator:
    def test_a_valid_result_passes(self) -> None:
        validation = validate_trainability_result(
            "angle", {"n_features": 4}, _valid_result()
        )
        assert validation.all_passed, [
            c.message for c in validation.results if not c.passed
        ]

    def test_zero_variance_is_a_failure_for_every_encoding(self) -> None:
        """The old exemptions for basis and reps=1 IQP must not come back."""
        for name, params in (
            ("basis", {"n_features": 4}),
            ("iqp", {"n_features": 4, "reps": 1}),
        ):
            validation = validate_trainability_result(
                name, params, _valid_result(gradient_variance=0.0)
            )
            failed = {c.check_name for c in validation.results if not c.passed}
            assert "gradient_variance_positive" in failed

    def test_results_from_the_old_definition_are_rejected(self) -> None:
        old = {
            k: v
            for k, v in _valid_result().items()
            if k
            not in {
                "observable",
                "n_var_layers",
                "live_parameter_mask",
                "n_live_parameters",
            }
        }
        checks = _validate_light_cone(old)
        assert [c.check_name for c in checks] == ["provenance_present"]
        assert not checks[0].passed

    def test_a_live_dead_parameter_is_caught(self) -> None:
        variances = _valid_result()["per_parameter_variance"]
        variances[7] = 1e-4  # outside the light cone, but not zero
        checks = {
            c.check_name: c
            for c in _validate_light_cone(
                _valid_result(per_parameter_variance=variances)
            )
        }
        assert not checks["dead_parameters_have_zero_variance"].passed

    def test_inconsistent_live_count_is_caught(self) -> None:
        checks = {
            c.check_name: c
            for c in _validate_light_cone(_valid_result(n_live_parameters=16))
        }
        assert not checks["provenance_consistent"].passed

    def test_a_read_out_that_misses_qubits_is_caught(self) -> None:
        """Two layers on four qubits: the defect of the earlier results."""
        two_layers = _valid_result(
            per_parameter_variance=[0.3, 0.3, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0],
            live_parameter_mask=[True, True, False, False, True, False, False, False],
            n_live_parameters=3,
            n_var_layers=2,
        )
        failed = [c for c in _validate_light_cone(two_layers) if not c.passed]
        assert [c.check_name for c in failed] == ["readout_reaches_every_qubit"]
        assert failed[0].details["unread_qubits"] == [2, 3]

    @pytest.mark.parametrize(
        ("n_qubits", "n_var_layers", "exact"),
        [(1, 2, 1 / 2), (2, 2, 7 / 24), (4, 2, 7 / 24), (3, 3, 3 / 16)]
        + [(4, 4, 31 / 256)],
    )
    def test_exact_product_state_variance(
        self, n_qubits: int, n_var_layers: int, exact: float
    ) -> None:
        assert product_state_gradient_variance(n_qubits, n_var_layers) == exact

    @pytest.mark.parametrize("n_qubits, n_var_layers", [(3, 2), (3, 3), (4, 4)])
    def test_exact_variance_agrees_with_the_simulator(
        self, n_qubits: int, n_var_layers: int
    ) -> None:
        """The same number from the simulator, by plain Monte Carlo over θ at
        four fixed inputs: the exact value does not depend on the data."""
        rng = np.random.default_rng(0)
        states = np.stack(
            [
                simulate_encoding_statevector(AngleEncoding(n_features=n_qubits), x)
                for x in rng.uniform(0, 1.0, (4, n_qubits))
            ]
        )
        thetas = rng.uniform(-np.pi, np.pi, (40_000, n_var_layers, n_qubits))
        _, gradients = variational_value_and_gradient_batch(
            states[np.arange(len(thetas)) % len(states)], thetas
        )
        live = live_parameter_mask(n_qubits, n_var_layers)
        estimate = np.mean(gradients.reshape(len(thetas), -1)[:, live] ** 2)
        assert estimate == pytest.approx(
            product_state_gradient_variance(n_qubits, n_var_layers), rel=0.03
        )

    @pytest.mark.parametrize(
        ("estimate", "passed"), [(31 / 256, True), (0.13, True), (0.2917, False)]
    )
    def test_departure_from_the_exact_value_is_caught(
        self, estimate: float, passed: bool
    ) -> None:
        """0.2917 is what two layers give on four qubits."""
        entry = {
            "status": "success",
            "encoding_name": "angle",
            "encoding_params": {"n_features": 4},
            "result": _valid_result(
                gradient_variance=estimate,
                gradient_variance_ci_lower=estimate - 0.012,
                gradient_variance_ci_upper=estimate + 0.012,
            ),
        }
        assert [c.passed for c in validate_exact_reference([entry])] == [passed]
        # Entangling encodings have no such reference.
        assert validate_exact_reference([{**entry, "encoding_name": "iqp"}]) == []

    @pytest.mark.parametrize("risk", ["high"])
    def test_non_entangling_barren_plateau_is_a_failure(self, risk: str) -> None:
        validation = validate_trainability_result(
            "basis", {"n_features": 4}, _valid_result(barren_plateau_risk=risk)
        )
        failed = {c.check_name for c in validation.results if not c.passed}
        assert "non_entangling_no_barren_plateau" in failed
