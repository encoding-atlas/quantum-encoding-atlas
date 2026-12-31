"""The variational models must be able to use every feature they are given.

``<Z_0>`` after ``L`` layers of ``RY`` rotations and a CNOT chain depends on the
first ``L`` qubits of the encoded state and on no others. With two layers on
four qubits, an angle-encoded classifier returned the same prediction whatever
the values of features 2 and 3. The default is one layer per qubit; these tests
pin that rule, that it is the smallest one that works, and that every benchmarked
encoding can pass every feature on to the read-out.
"""

from __future__ import annotations

import inspect
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone

from encoding_atlas import AmplitudeEncoding, AngleEncoding, IQPEncoding, get_encoding
from encoding_atlas.analysis._utils import simulate_encoding_statevectors_batch
from encoding_atlas.analysis._variational import (
    default_n_var_layers,
    resolve_n_var_layers,
    variational_expectation_batch,
)
from encoding_atlas.benchmark import (
    EncodingBenchmark,
    VQCClassifier,
    VQCRegressor,
    evaluate_encoding,
)
from encoding_atlas.benchmark import runner as runner_module
from encoding_atlas.benchmark.vqc import run_vqc_regression_fold, run_vqc_single_fold

CONFIG = Path(__file__).parents[3] / "experiments" / "configs" / "stage6a_vqc.json"


def _random_unitary(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    return q


def _output_changes(
    states: np.ndarray, others: np.ndarray, n_var_layers: int, rng: np.random.Generator
) -> float:
    """Largest change of the read-out between paired states, over random angles."""
    n_qubits = states.shape[1].bit_length() - 1
    change = 0.0
    for _ in range(25):
        theta = rng.uniform(-np.pi, np.pi, (n_var_layers, n_qubits))
        difference = variational_expectation_batch(
            states, theta
        ) - variational_expectation_batch(others, theta)
        change = max(change, float(np.abs(difference).max()))
    return change


def _features_read(encoding: Any, n_var_layers: int) -> list[bool]:
    """Whether each feature, changed on its own, can change the read-out."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, np.pi / 2, (20, encoding.n_features))
    states = simulate_encoding_statevectors_batch(encoding, X)
    read = []
    for feature in range(encoding.n_features):
        X_other = X.copy()
        X_other[:, feature] = rng.uniform(0.0, np.pi / 2, len(X))
        others = simulate_encoding_statevectors_batch(encoding, X_other)
        change = _output_changes(states, others, n_var_layers, rng)
        # Either a real effect or round-off, nothing in between.
        assert change > 1e-2 or change < 1e-10
        read.append(change > 1e-2)
    return read


def _benchmarked_encodings() -> list[Any]:
    """Every encoding, at every width, of the published VQC benchmark."""
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    cases = []
    for entry in config["encodings"]:
        scalars = {
            key: value[0] if isinstance(value, list) else value
            for key, value in entry["params"].items()
        }
        for width in entry["params"]["n_features"]:
            params = {**scalars, "n_features": width}
            cases.append(
                pytest.param(entry["name"], params, id=f"{entry['name']}-{width}")
            )
    return cases


# =============================================================================
# The rule
# =============================================================================


class TestLayerRule:
    @pytest.mark.parametrize("n_var_layers", range(1, 6))
    @pytest.mark.parametrize("n_qubits", range(1, 6))
    def test_read_out_depends_on_exactly_the_first_layers_qubits(
        self, n_qubits: int, n_var_layers: int
    ) -> None:
        """A unitary on qubit q changes ⟨Z₀⟩ if and only if q < L."""
        rng = np.random.default_rng(n_qubits * 10 + n_var_layers)
        shape = (8,) + (2,) * n_qubits
        states = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        states /= np.linalg.norm(states.reshape(8, -1), axis=1).reshape(
            (8,) + (1,) * n_qubits
        )
        for qubit in range(n_qubits):
            rotated = np.moveaxis(
                np.tensordot(states, _random_unitary(rng), axes=([qubit + 1], [1])),
                -1,
                qubit + 1,
            )
            change = _output_changes(
                states.reshape(8, -1), rotated.reshape(8, -1), n_var_layers, rng
            )
            if qubit < n_var_layers:
                assert change > 1e-2
            else:
                assert change < 1e-12

    @pytest.mark.parametrize(
        ("n_qubits", "layers"), [(1, 2), (2, 2), (3, 3), (4, 4), (8, 8)]
    )
    def test_default(self, n_qubits: int, layers: int) -> None:
        assert default_n_var_layers(n_qubits) == layers
        assert resolve_n_var_layers(None, n_qubits) == layers

    def test_an_explicit_number_is_kept(self) -> None:
        for value in (1, 7, np.int64(3)):
            resolved = resolve_n_var_layers(value, 4)
            assert resolved == value
            assert type(resolved) is int

    @pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
    def test_invalid_numbers_are_rejected(self, value: object) -> None:
        with pytest.raises(ValueError, match="n_var_layers must be a positive integer"):
            resolve_n_var_layers(value, 4)

    def test_a_circuit_needs_a_qubit(self) -> None:
        with pytest.raises(ValueError, match="n_qubits"):
            default_n_var_layers(0)


# =============================================================================
# The benchmarked encodings
# =============================================================================


class TestBenchmarkedEncodings:
    @pytest.mark.parametrize(("name", "params"), _benchmarked_encodings())
    def test_every_feature_can_change_the_prediction(
        self, name: str, params: dict[str, Any]
    ) -> None:
        encoding = get_encoding(name, **params)
        layers = default_n_var_layers(encoding.n_qubits)
        assert _features_read(encoding, layers) == [True] * encoding.n_features

    @pytest.mark.parametrize(
        "name", ["angle", "basis", "symmetry_inspired", "swap_equivariant"]
    )
    def test_two_layers_hid_half_the_features(self, name: str) -> None:
        """The measured defect, and proof that the check above can fail."""
        encoding = get_encoding(name, n_features=4)
        assert _features_read(encoding, 2) == [True, True, False, False]


# =============================================================================
# The estimators
# =============================================================================


@pytest.fixture(scope="module")
def last_feature_task() -> tuple[np.ndarray, np.ndarray]:
    """Four features, of which only the last one carries the label."""
    X = np.random.default_rng(0).uniform(0.0, np.pi, (60, 4))
    y = np.array([0, 1] * 30)
    X[:, 3] = np.where(y == 1, 2.4, 0.7) + 0.2 * np.cos(X[:, 0])
    return X, y


class TestEstimators:
    def test_classifier_learns_from_the_last_feature(
        self, last_feature_task: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = last_feature_task
        model = VQCClassifier(AngleEncoding(n_features=4), lr=0.1, epochs=12, seed=0)
        model.fit(X[:40], y[:40])
        assert model.n_var_layers_ == 4
        assert np.asarray(model.params_).shape == (4, 4)
        assert model.score(X[40:], y[40:]) >= 0.9

    def test_regressor_learns_from_the_last_feature(
        self, last_feature_task: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, _ = last_feature_task
        target = np.cos(X[:, 3])
        model = VQCRegressor(AngleEncoding(n_features=4), lr=0.1, epochs=12, seed=0)
        model.fit(X[:40], target[:40])
        assert model.n_var_layers_ == 4
        # A model that cannot see the feature scores below zero.
        assert model.score(X[40:], target[40:]) >= 0.5

    @pytest.mark.parametrize("model_class", [VQCClassifier, VQCRegressor])
    def test_fewer_layers_than_qubits_warn_and_cannot_see_the_rest(
        self,
        model_class: type,
        last_feature_task: tuple[np.ndarray, np.ndarray],
    ) -> None:
        X, y = last_feature_task
        model = model_class(AngleEncoding(n_features=4), 2, epochs=1, seed=0)
        with pytest.warns(UserWarning, match="reads out 2 of the encoding's 4 qubits"):
            model.fit(X[:10], y[:10])
        assert model.n_var_layers_ == 2

        output = getattr(model, "predict_proba", model.predict)
        X_other = X[:10].copy()
        X_other[:, 2:] = X[10:20, 2:]
        assert_allclose(output(X_other), output(X[:10]), atol=1e-12)
        X_other[:, 1] = X[10:20, 1]
        assert np.abs(output(X_other) - output(X[:10])).max() > 1e-3

    @pytest.mark.parametrize("model_class", [VQCClassifier, VQCRegressor])
    def test_one_layer_too_few_warns_at_the_call_to_fit(
        self, model_class: type
    ) -> None:
        X = np.random.default_rng(1).uniform(0, 1, (4, 3))
        model = model_class(AngleEncoding(n_features=3), 2, epochs=1)
        with pytest.warns(UserWarning, match="reads out 2 of") as caught:
            model.fit(X, [0, 1, 0, 1])
        (warning,) = [w for w in caught if "reads out" in str(w.message)]
        assert warning.filename == __file__

    @pytest.mark.parametrize("model_class", [VQCClassifier, VQCRegressor])
    @pytest.mark.parametrize("n_var_layers", [None, 3, 4])
    def test_enough_layers_do_not_warn(
        self, model_class: type, n_var_layers: int | None
    ) -> None:
        X = np.random.default_rng(1).uniform(0, 1, (4, 3))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model = model_class(IQPEncoding(n_features=3), n_var_layers, epochs=1)
            model.fit(X, [0, 1, 0, 1])
        assert model.n_var_layers_ == (n_var_layers or 3)

    def test_layers_follow_qubits_not_features(self) -> None:
        """Amplitude encoding holds four features on two qubits."""
        X = np.random.default_rng(1).uniform(0.1, 1, (4, 4))
        model = VQCClassifier(AmplitudeEncoding(n_features=4), epochs=1)
        assert model.fit(X, [0, 1, 0, 1]).n_var_layers_ == 2

    def test_layers_follow_the_encoding_set_last(self) -> None:
        """The parameter stays None, so clones and ``set_params`` re-resolve it."""
        rng = np.random.default_rng(1)
        y = [0, 1, 0, 1]
        model = VQCClassifier(AngleEncoding(n_features=2), epochs=1, seed=0)
        model.fit(rng.uniform(0, 1, (4, 2)), y)
        assert (model.n_var_layers, model.n_var_layers_) == (None, 2)
        assert clone(model).n_var_layers is None

        X = rng.uniform(0, 1, (4, 3))
        model.set_params(encoding=AngleEncoding(n_features=3)).fit(X, y)
        assert (model.n_var_layers, model.n_var_layers_) == (None, 3)

        # A parameter changed after fit does not touch the fitted model.
        before = model.predict_proba(X)
        model.set_params(n_var_layers=1)
        model._qnode = None  # as after unpickling: the circuit is rebuilt
        assert_allclose(model.predict_proba(X), before, atol=1e-12)

    def test_multiclass_ensemble_uses_the_same_rule(self) -> None:
        X = np.random.default_rng(1).uniform(0, 1, (6, 3))
        y = np.array([0, 1, 2, 0, 1, 2])
        model = VQCClassifier(AngleEncoding(n_features=3), epochs=1, seed=0).fit(X, y)
        assert model.n_var_layers_ == 3
        assert [m.n_var_layers_ for m in model._ovr_models] == [3, 3, 3]


class TestBenchmarkEntryPoints:
    def test_every_default_defers_to_the_model(self) -> None:
        for function, name in (
            (VQCClassifier, "n_var_layers"),
            (VQCRegressor, "n_var_layers"),
            (run_vqc_single_fold, "n_var_layers"),
            (run_vqc_regression_fold, "n_var_layers"),
            (evaluate_encoding, "vqc_layers"),
            (EncodingBenchmark, "vqc_layers"),
        ):
            assert inspect.signature(function).parameters[name].default is None

    @pytest.mark.parametrize("vqc_layers", [None, 5])
    @pytest.mark.parametrize("task", ["classification", "regression"])
    def test_vqc_layers_reach_the_model(
        self, monkeypatch: pytest.MonkeyPatch, task: str, vqc_layers: int | None
    ) -> None:
        seen: list[int | None] = []
        fold = (
            "run_vqc_single_fold"
            if task == "classification"
            else "run_vqc_regression_fold"
        )
        real = getattr(runner_module, fold)

        def spy(*args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs["n_var_layers"])
            return real(*args, **kwargs)

        monkeypatch.setattr(runner_module, fold, spy)
        X = np.random.default_rng(0).uniform(0, 1, (12, 3))
        options = {} if vqc_layers is None else {"vqc_layers": vqc_layers}
        result = evaluate_encoding(
            AngleEncoding(n_features=3),
            X,
            np.array([0, 1] * 6),
            method="vqc",
            task=task,
            n_folds=2,
            vqc_epochs=1,
            **options,
        )
        assert result["n_failed"] == 0
        assert seen == [vqc_layers] * 2
