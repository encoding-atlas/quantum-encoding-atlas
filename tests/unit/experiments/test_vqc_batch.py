"""The lock-step statevector trainer reproduces the reference VQC exactly.

Stage 6a trains its classifiers with :func:`experiments.vqc.train_vqc_batch`
instead of :class:`experiments.vqc.VQCClassifier` (a PennyLane QNode trained
by PennyLane's optimizer) because nested cross-validation trains sixteen
models per outer fold. The substitution is only legitimate if the two
implementations train the same model the same way, so these tests hold the
batch trainer to the QNode reference on everything that can affect a
prediction:

- the angles inside the read-out's light cone, to rounding, after training;
- the per-epoch loss history, to rounding;
- every prediction on held-out data.

Angles *outside* the light cone have an identically zero gradient. PennyLane's
adjoint returns round-off (~1e-17) for them, which Adam's normalisation turns
into ~1e-9 moves; the batch returns exact zeros. Neither can change any output,
and the tests check exactly that.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from numpy.testing import assert_allclose

from encoding_atlas import get_encoding
from encoding_atlas.analysis._utils import simulate_encoding_statevectors_batch
from encoding_atlas.analysis._variational import live_parameter_mask

pytest.importorskip("pennylane")

from experiments.vqc import (  # noqa: E402
    VQCClassifier,
    VQCTrainingJob,
    predict_from_states,
    predict_proba_from_states,
    run_vqc_single_fold,
    train_vqc_batch,
)

# Agreement between two exact implementations after many Adam steps.
TIGHT = 1e-12

CASES = [
    ("angle", {"n_features": 2, "rotation": "Y"}),
    ("iqp", {"n_features": 4, "reps": 2}),
    ("data_reuploading", {"n_features": 4, "n_layers": 2}),
    ("amplitude", {"n_features": 4}),
]


def _data(n_features: int, n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 2 * np.pi, size=(n_samples, n_features))
    y = (np.sin(X[:, 0]) + 0.3 * X[:, -1] > 1.0).astype(np.intp)
    if y.min() == y.max():  # keep both classes present
        y[0] = 1 - y[0]
    return X, y


@pytest.mark.parametrize("n_var_layers", [None, 2])
@pytest.mark.parametrize(("name", "params"), CASES, ids=[c[0] for c in CASES])
def test_matches_the_pennylane_classifier(
    name: str, params: dict, n_var_layers: int | None
) -> None:
    encoding = get_encoding(name, **params)
    X, y = _data(encoding.n_features, 20, seed=3)
    X_test, _ = _data(encoding.n_features, 15, seed=4)

    reference = VQCClassifier(encoding, n_var_layers, lr=0.05, epochs=12, seed=17)
    reference.fit(X, y)
    fit = train_vqc_batch(
        [VQCTrainingJob(simulate_encoding_statevectors_batch(encoding, X), y, 17)],
        n_var_layers=n_var_layers,
        lr=0.05,
        epochs=12,
    )[0]

    n_qubits = encoding.n_qubits
    layers = n_var_layers or max(2, n_qubits)
    ref_params = np.asarray(reference.params_)
    assert fit.params.shape == ref_params.shape == (layers, n_qubits)
    live = live_parameter_mask(n_qubits, layers).reshape(layers, n_qubits)
    assert_allclose(fit.params[live], ref_params[live], atol=TIGHT)
    assert np.max(np.abs(fit.params[~live] - ref_params[~live]), initial=0.0) < 1e-6
    assert_allclose(fit.loss_history, reference.loss_history_, atol=TIGHT)
    assert fit.status == reference.status_ == "success"

    test_states = simulate_encoding_statevectors_batch(encoding, X_test)
    assert_allclose(
        predict_proba_from_states(test_states, fit.params),
        reference.predict_proba(X_test),
        atol=1e-9,
    )
    assert np.array_equal(
        predict_from_states(test_states, fit.params), reference.predict(X_test)
    )


@pytest.mark.parametrize("n_var_layers", [2, 4])
def test_dead_angles_cannot_change_the_output(n_var_layers: int) -> None:
    """Moving an angle outside the light cone leaves every prediction intact."""
    encoding = get_encoding("iqp", n_features=4, reps=2)
    X, y = _data(4, 16, seed=5)
    states = simulate_encoding_statevectors_batch(encoding, X)
    fit = train_vqc_batch(
        [VQCTrainingJob(states, y, 1)], n_var_layers=n_var_layers, epochs=3
    )[0]
    live = live_parameter_mask(4, n_var_layers).reshape(n_var_layers, 4)
    moved = fit.params.copy()
    moved[~live] += 1.234
    assert_allclose(
        predict_proba_from_states(states, moved),
        predict_proba_from_states(states, fit.params),
        atol=1e-12,
    )


def test_initial_angles_and_shuffles_follow_the_seed() -> None:
    """One epoch at lr→0 leaves the seeded initial angles (the classifier's
    rng.uniform(-π, π, (L, n)) draw) unchanged to within the step size."""
    encoding = get_encoding("angle", n_features=2)
    X, y = _data(2, 8, seed=6)
    states = simulate_encoding_statevectors_batch(encoding, X)
    fit = train_vqc_batch([VQCTrainingJob(states, y, 99)], lr=1e-12, epochs=1)[0]
    expected = np.random.default_rng(99).uniform(-np.pi, np.pi, size=(2, 2))
    assert_allclose(fit.params, expected, atol=1e-9)


def test_every_trainer_defaults_to_one_layer_per_qubit() -> None:
    """The defaults defer to the shared rule, so no entry point can train a
    classifier that is blind to part of the encoded state."""
    for entry_point in (
        VQCClassifier,
        run_vqc_single_fold,
        train_vqc_batch,
    ):
        default = inspect.signature(entry_point).parameters["n_var_layers"].default
        assert default is None, entry_point.__name__

    encoding = get_encoding("angle", n_features=3)
    X, y = _data(3, 8, seed=1)
    model = VQCClassifier(encoding, epochs=1, seed=0).fit(X, y)
    assert model.params_.shape == (3, 3)
    states = simulate_encoding_statevectors_batch(encoding, X)
    assert train_vqc_batch([VQCTrainingJob(states, y, 0)], epochs=1)[
        0
    ].params.shape == (3, 3)


class TestJobsAreIndependent:
    def _jobs(self) -> list[VQCTrainingJob]:
        encoding = get_encoding("iqp", n_features=2, reps=1)
        jobs = []
        for k, size in enumerate([10, 11, 10, 25, 26]):
            X, y = _data(2, size, seed=40 + k)
            jobs.append(
                VQCTrainingJob(
                    simulate_encoding_statevectors_batch(encoding, X), y, 7 + k
                )
            )
        return jobs

    def test_batch_equals_one_at_a_time(self) -> None:
        jobs = self._jobs()
        together = train_vqc_batch(jobs, epochs=6, lr=0.05)
        for job, fit in zip(jobs, together):
            alone = train_vqc_batch([job], epochs=6, lr=0.05)[0]
            assert_allclose(fit.params, alone.params, atol=0.0)
            assert fit.loss_history == alone.loss_history
            assert fit.status == alone.status

    def test_order_does_not_matter(self) -> None:
        jobs = self._jobs()
        forward = train_vqc_batch(jobs, epochs=4)
        backward = train_vqc_batch(jobs[::-1], epochs=4)[::-1]
        for a, b in zip(forward, backward):
            assert_allclose(a.params, b.params, atol=0.0)
            assert a.loss_history == b.loss_history


def _confidently_wrong_seed() -> int:
    """A seed whose initial RY angle predicts class 1 with certainty.

    With one qubit, one layer and the encoded state |0>, the read-out is
    <Z0> = cos θ. For labels 0 the loss is -log((1 - cos θ) / 2), above 10
    when cos θ > 1 - 2e^-10.
    """
    for seed in range(20000):
        theta = np.random.default_rng(seed).uniform(-np.pi, np.pi, size=(1, 1))[0, 0]
        if np.cos(theta) > 1 - 8e-5:
            return seed
    raise AssertionError("no confidently wrong initialisation in 20000 seeds")


def test_divergence_rule_matches_the_classifier() -> None:
    """A mean epoch loss above 10 stops training, as in VQCClassifier.fit."""
    encoding = get_encoding("basis", n_features=1)
    X = np.zeros((6, 1))  # every sample encodes |0>
    y = np.zeros(6, dtype=np.intp)
    states = simulate_encoding_statevectors_batch(encoding, X)
    seed = _confidently_wrong_seed()

    reference = VQCClassifier(encoding, n_var_layers=1, lr=1e-12, epochs=5, seed=seed)
    reference.fit(X, y)
    fit = train_vqc_batch(
        [VQCTrainingJob(states, y, seed)], n_var_layers=1, lr=1e-12, epochs=5
    )[0]

    assert reference.status_ == "diverged"
    assert fit.status == "diverged"
    assert len(fit.loss_history) == len(reference.loss_history_) == 1
    assert fit.loss_history[0] > 10
    assert fit.loss_history == pytest.approx(reference.loss_history_, abs=TIGHT)


def test_a_diverged_job_does_not_affect_its_batch() -> None:
    encoding = get_encoding("basis", n_features=1)
    states = simulate_encoding_statevectors_batch(encoding, np.zeros((6, 1)))
    y = np.zeros(6, dtype=np.intp)
    healthy = VQCTrainingJob(states, y, 3)
    doomed = VQCTrainingJob(states, y, _confidently_wrong_seed())
    together = train_vqc_batch([healthy, doomed], n_var_layers=1, lr=1e-12, epochs=4)
    alone = train_vqc_batch([healthy], n_var_layers=1, lr=1e-12, epochs=4)[0]
    assert together[1].status == "diverged"
    assert together[0].loss_history == alone.loss_history
    assert_allclose(together[0].params, alone.params, atol=0.0)


class TestValidation:
    def _job(self, **overrides) -> VQCTrainingJob:
        fields = {
            "states": np.eye(4, dtype=complex)[:3],
            "labels": np.array([0, 1, 0]),
            "seed": 0,
        }
        fields.update(overrides)
        return VQCTrainingJob(**fields)

    def test_empty(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            train_vqc_batch([])

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            (
                {"states": np.zeros((0, 4), dtype=complex), "labels": np.zeros(0)},
                "n_samples >= 1",
            ),
            ({"labels": np.array([0, 1])}, "to match its states"),
            ({"labels": np.array([0, 2, 1])}, r"in \{0, 1\}"),
            ({"states": np.full((3, 4), np.nan, dtype=complex)}, "non-finite"),
            ({"states": np.ones((3, 3), dtype=complex)}, "power of two"),
        ],
    )
    def test_malformed_job(self, overrides: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            train_vqc_batch([self._job(**overrides)])

    def test_mixed_qubit_counts(self) -> None:
        other = self._job(states=np.eye(8, dtype=complex)[:3])
        with pytest.raises(ValueError, match="one qubit count"):
            train_vqc_batch([self._job(), other])

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"n_var_layers": 0}, "n_var_layers"),
            ({"n_var_layers": True}, "n_var_layers"),
            ({"epochs": 0}, "epochs"),
            ({"lr": 0.0}, "lr"),
            ({"lr": float("nan")}, "lr"),
        ],
    )
    def test_hyperparameters(self, kwargs: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            train_vqc_batch([self._job()], **kwargs)


def _clipped_seed() -> int:
    """A seed whose initial angle makes every |0> sample confidently class 1.

    One qubit, one layer: <Z0> = cos θ, so p = (1 + cos θ) / 2 passes the
    loss's upper clip 1 - 1e-7 once cos θ > 1 - 2e-7.
    """
    for seed in range(200_000):
        theta = np.random.default_rng(seed).uniform(-np.pi, np.pi, size=(1, 1))[0, 0]
        if np.cos(theta) > 1 - 1.9e-7:
            return seed
    raise AssertionError("no clipped initialisation in 200000 seeds")


def test_gradient_vanishes_where_the_probability_clip_is_active() -> None:
    """autograd's ``clip`` passes no gradient at the bound, so a sample past
    the clip must not move the angles — as in VQCClassifier.fit."""
    encoding = get_encoding("basis", n_features=1)
    X = np.zeros((5, 1))
    y = np.ones(5, dtype=np.intp)
    states = simulate_encoding_statevectors_batch(encoding, X)
    seed = _clipped_seed()
    initial = np.random.default_rng(seed).uniform(-np.pi, np.pi, size=(1, 1))

    fit = train_vqc_batch(
        [VQCTrainingJob(states, y, seed)], n_var_layers=1, lr=0.05, epochs=3
    )[0]
    assert_allclose(fit.params, initial, atol=0.0)  # exactly unmoved

    reference = VQCClassifier(encoding, n_var_layers=1, lr=0.05, epochs=3, seed=seed)
    reference.fit(X, y)
    assert_allclose(fit.params, np.asarray(reference.params_), atol=TIGHT)
    assert_allclose(fit.loss_history, reference.loss_history_, atol=TIGHT)
