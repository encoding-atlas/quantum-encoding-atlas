"""Variational Quantum Classifier for Stage 6a experiments.

This module implements a lightweight VQC for benchmarking quantum encodings
on classification tasks. The architecture follows the standard pattern:

    Encoding(x) → Variational(θ) → Measurement → Classical output

The variational ansatz consists of L layers, each containing:
1. RY rotations on each qubit (parameterized by θ)
2. A linear CNOT chain for entanglement

The measurement is the expectation value of Z on qubit 0, which is mapped
to class probabilities via (1 + ⟨Z⟩) / 2.

After L layers that expectation depends on qubits 0 … L-1 of the encoded state
and on no others, so the benchmark uses one layer per qubit (at least two):
the shallowest ansatz with which every encoded feature can reach the read-out
(:func:`encoding_atlas.analysis._variational.default_n_var_layers`).

Training uses binary cross-entropy loss with the Adam optimizer (online SGD
with per-epoch shuffling for order-independent training dynamics).

Two implementations of the same model
-------------------------------------
:class:`VQCClassifier` builds the circuit as a PennyLane QNode and trains it
with PennyLane's optimizer. It is the reference definition of the model.

:func:`train_vqc_batch` trains many such classifiers at once from encoded
statevectors that have already been simulated. Each model follows exactly the
procedure of :meth:`VQCClassifier.fit` — the same seeded initialisation and
shuffles, the same loss, PennyLane's Adam update, the same divergence rule —
but the variational circuit and its exact gradient are evaluated in NumPy
(:mod:`encoding_atlas.analysis._variational`) for all models in lock-step.
Stage 6a needs this: selecting each encoding's feature range by nested
cross-validation trains sixteen models per outer fold, and simulating the
encoding inside every optimisation step (as the QNode does) made the
single-model protocol alone take 170 hours. The two implementations agree to
floating-point precision; ``tests/unit/experiments/test_vqc_batch.py`` holds
them to it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from encoding_atlas.analysis._variational import resolve_n_var_layers

logger = logging.getLogger(__name__)

# Maximum loss value before considering training diverged
_MAX_LOSS = 10.0

# The probability clip applied inside the loss, as in VQCClassifier.fit.
_PROB_CLIP = 1e-7

# PennyLane AdamOptimizer defaults (pennylane.optimize.AdamOptimizer), which
# VQCClassifier uses unchanged.
_ADAM_BETA1 = 0.9
_ADAM_BETA2 = 0.99
_ADAM_EPS = 1e-8


class VQCClassifier:
    """Variational Quantum Classifier with configurable encoding.

    Architecture
    ------------
    |0⟩ ─── Encoding(x) ─── Variational(θ) ─── ⟨Z₀⟩ ─── threshold ─── class

    The variational ansatz is L layers of:
        [RY(θ) on each qubit] → [linear CNOT chain]

    Parameters
    ----------
    encoding : BaseEncoding
        The quantum encoding to use. Must have a get_circuit() method
        that returns a PennyLane-compatible circuit function.
    n_var_layers : int or None, default=None
        Number of variational layers after encoding. ``None`` uses one layer
        per qubit, and at least two.
    lr : float, default=0.01
        Learning rate for Adam optimizer.
    epochs : int, default=100
        Number of training epochs.
    seed : int, optional
        Random seed for parameter initialization and reproducibility.

    Attributes
    ----------
    params_ : np.ndarray or None
        Trained variational parameters, shape (n_var_layers, n_qubits).
        None before fit() is called.
    loss_history_ : list[float]
        Training loss per epoch. Empty before fit() is called.
    status_ : str
        Training status: 'not_fitted', 'success', 'diverged'.

    Examples
    --------
    >>> from encoding_atlas import IQPEncoding
    >>> encoding = IQPEncoding(n_features=2, reps=1)
    >>> vqc = VQCClassifier(encoding, n_var_layers=2, epochs=50, seed=42)
    >>> X_train = np.array([[0.1, 0.2], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
    >>> y_train = np.array([0, 0, 1, 1])
    >>> vqc.fit(X_train, y_train)
    >>> predictions = vqc.predict(X_train)
    """

    def __init__(
        self,
        encoding: Any,
        n_var_layers: Optional[int] = None,
        lr: float = 0.01,
        epochs: int = 100,
        seed: Optional[int] = None,
    ) -> None:
        if n_var_layers is not None and n_var_layers < 1:
            raise ValueError(f"n_var_layers must be at least 1, got {n_var_layers}")
        if lr <= 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {epochs}")

        self.encoding = encoding
        self.n_var_layers = resolve_n_var_layers(n_var_layers, encoding.n_qubits)
        self.lr = lr
        self.epochs = epochs
        self.seed = seed

        # Attributes set during training
        self.params_: Optional[NDArray[np.floating]] = None
        self.loss_history_: list[float] = []
        self.status_: str = "not_fitted"

        # Internal caching
        self._qnode: Optional[Any] = None
        self._device: Optional[Any] = None
        self._n_qubits: int = encoding.n_qubits

    def _build_circuit(self) -> None:
        """Build the PennyLane QNode for the VQC.

        The circuit consists of:
        1. Encoding layer: Apply the quantum encoding to input x
        2. Variational layers: RY rotations + CNOT chain
        3. Measurement: Expectation of Z on qubit 0
        """
        import pennylane as qml

        n_qubits = self._n_qubits
        n_var_layers = self.n_var_layers

        # Create device
        self._device = qml.device("lightning.qubit", wires=n_qubits)

        # Store encoding reference for closure
        encoding = self.encoding

        @qml.qnode(self._device, interface="autograd", diff_method="adjoint")
        def circuit(x: NDArray[np.floating], params: NDArray[np.floating]) -> float:
            """VQC circuit: encoding + variational + measurement.

            Parameters
            ----------
            x : array, shape (n_features,)
                Input features.
            params : array, shape (n_var_layers, n_qubits)
                Variational parameters.

            Returns
            -------
            float
                Expectation value ⟨Z₀⟩ ∈ [-1, +1].
            """
            # Apply encoding
            # get_circuit returns a callable that applies gates when invoked
            encoding_circuit = encoding.get_circuit(x, backend="pennylane")
            encoding_circuit()  # Apply the encoding gates

            # Variational ansatz
            for layer in range(n_var_layers):
                # RY rotations on each qubit
                for i in range(n_qubits):
                    qml.RY(params[layer, i], wires=i)
                # Linear CNOT chain for entanglement
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

            # Measurement: expectation of Z on qubit 0
            return qml.expval(qml.PauliZ(0))

        self._qnode = circuit
        logger.debug(
            "Built VQC circuit: n_qubits=%d, n_var_layers=%d",
            n_qubits, n_var_layers
        )

    def fit(
        self,
        X: NDArray[np.floating],
        y: NDArray[np.intp],
    ) -> "VQCClassifier":
        """Train the classifier on the given data.

        Uses binary cross-entropy loss with Adam optimizer (online SGD).
        Each epoch processes all samples individually in shuffled order,
        updating parameters after each sample.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training features.
        y : np.ndarray, shape (n_samples,)
            Training labels, values in {0, 1}.

        Returns
        -------
        self : VQCClassifier
            The fitted classifier.

        Notes
        -----
        Training data is shuffled at the start of each epoch using the
        seeded RNG to prevent order-dependent bias in the optimizer's
        internal state. The same seed always produces the same shuffle
        sequence, ensuring full reproducibility.

        Training may stop early if:
        - Loss becomes NaN
        - Loss exceeds _MAX_LOSS (indicates divergence)

        The status_ attribute indicates training outcome:
        - 'success': Training completed normally
        - 'diverged': Training stopped due to divergence
        """
        import pennylane as qml
        from pennylane import numpy as pnp

        if self._qnode is None:
            self._build_circuit()

        # Initialize parameters
        rng = np.random.default_rng(self.seed)
        self.params_ = pnp.array(
            rng.uniform(-np.pi, np.pi, size=(self.n_var_layers, self._n_qubits)),
            requires_grad=True,
        )

        # Setup optimizer
        opt = qml.AdamOptimizer(stepsize=self.lr)

        self.loss_history_ = []
        self.status_ = "success"

        n_samples = len(X)

        logger.debug(
            "Starting VQC training: epochs=%d, n_samples=%d, lr=%f",
            self.epochs, n_samples, self.lr
        )

        for epoch in range(self.epochs):
            epoch_loss = 0.0

            # Shuffle training data each epoch to eliminate order-dependent
            # bias in Adam's momentum/velocity estimates.
            indices = rng.permutation(n_samples)
            X_epoch = X[indices]
            y_epoch = y[indices]

            for xi, yi in zip(X_epoch, y_epoch):
                # Define cost function for this sample
                def cost(params: NDArray[np.floating]) -> float:
                    """Binary cross-entropy loss for a single sample."""
                    # Get prediction ⟨Z⟩ ∈ [-1, +1]
                    pred = self._qnode(xi, params)
                    # Map to probability p ∈ [0, 1]
                    p = (pred + 1) / 2
                    # Clip for numerical stability
                    p = pnp.clip(p, 1e-7, 1 - 1e-7)
                    # Binary cross-entropy: -[y*log(p) + (1-y)*log(1-p)]
                    loss = -yi * pnp.log(p) - (1 - yi) * pnp.log(1 - p)
                    return loss

                # Optimization step
                self.params_, loss = opt.step_and_cost(cost, self.params_)
                epoch_loss += float(loss)

            # Average loss for this epoch
            avg_loss = epoch_loss / n_samples
            self.loss_history_.append(avg_loss)

            # Check for divergence
            if np.isnan(avg_loss) or avg_loss > _MAX_LOSS:
                logger.warning(
                    "Training diverged at epoch %d with loss=%f",
                    epoch, avg_loss
                )
                self.status_ = "diverged"
                break

            if (epoch + 1) % 20 == 0:
                logger.debug("Epoch %d/%d, loss=%.4f", epoch + 1, self.epochs, avg_loss)

        logger.debug(
            "Training completed: status=%s, final_loss=%.4f",
            self.status_,
            self.loss_history_[-1] if self.loss_history_ else float('nan')
        )

        return self

    def predict_proba(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        """Predict class probabilities for input samples.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Input features.

        Returns
        -------
        proba : np.ndarray, shape (n_samples, 2)
            Class probabilities. Column 0 is P(class=0), column 1 is P(class=1).

        Raises
        ------
        ValueError
            If the model has not been fitted.
        """
        if self.params_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        if self._qnode is None:
            self._build_circuit()

        predictions = []
        for xi in X:
            # Get ⟨Z⟩ ∈ [-1, +1]
            exp_val = float(self._qnode(xi, self.params_))
            # Map to P(class=1) = (1 + ⟨Z⟩) / 2
            p1 = (1 + exp_val) / 2
            # Ensure valid probabilities
            p1 = np.clip(p1, 0.0, 1.0)
            predictions.append([1 - p1, p1])

        return np.array(predictions)

    def predict(self, X: NDArray[np.floating]) -> NDArray[np.intp]:
        """Predict class labels for input samples.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Input features.

        Returns
        -------
        y_pred : np.ndarray, shape (n_samples,)
            Predicted class labels in {0, 1}.

        Raises
        ------
        ValueError
            If the model has not been fitted.
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(np.intp)

    def score(self, X: NDArray[np.floating], y: NDArray[np.intp]) -> float:
        """Compute classification accuracy.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Input features.
        y : np.ndarray, shape (n_samples,)
            True labels.

        Returns
        -------
        accuracy : float
            Classification accuracy (proportion of correct predictions).

        Raises
        ------
        ValueError
            If the model has not been fitted.
        """
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y))

    def get_final_loss(self) -> Optional[float]:
        """Get the final training loss.

        Returns
        -------
        float or None
            Final training loss, or None if not fitted.
        """
        if not self.loss_history_:
            return None
        return self.loss_history_[-1]


def run_vqc_single_fold(
    encoding: Any,
    X_train: NDArray[np.floating],
    X_test: NDArray[np.floating],
    y_train: NDArray[np.intp],
    y_test: NDArray[np.intp],
    n_var_layers: Optional[int] = None,
    lr: float = 0.01,
    epochs: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Run VQC training and evaluation for a single fold.

    Convenience function that encapsulates the full train-evaluate cycle
    and returns all relevant metrics in a dictionary.

    Parameters
    ----------
    encoding : BaseEncoding
        The quantum encoding to use.
    X_train, X_test : np.ndarray
        Training and test features.
    y_train, y_test : np.ndarray
        Training and test labels.
    n_var_layers : int or None, default=None
        Number of variational layers. ``None`` uses one per qubit, and at least
        two.
    lr : float, default=0.01
        Learning rate.
    epochs : int, default=100
        Number of training epochs.
    seed : int, default=42
        Random seed.

    Returns
    -------
    dict
        Results dictionary with keys:
        - 'train_accuracy': float
        - 'test_accuracy': float
        - 'precision': float
        - 'recall': float
        - 'f1': float
        - 'final_loss': float or None
        - 'status': str ('success', 'diverged', or 'failed')
        - 'error': str (only if status='failed')
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    try:
        vqc = VQCClassifier(
            encoding=encoding,
            n_var_layers=n_var_layers,
            lr=lr,
            epochs=epochs,
            seed=seed,
        )
        vqc.fit(X_train, y_train)

        y_pred_train = vqc.predict(X_train)
        y_pred_test = vqc.predict(X_test)

        result = {
            "train_accuracy": float(np.mean(y_pred_train == y_train)),
            "test_accuracy": float(np.mean(y_pred_test == y_test)),
            "precision": float(precision_score(y_test, y_pred_test, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred_test, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred_test, zero_division=0)),
            "final_loss": vqc.get_final_loss(),
            "status": vqc.status_,
            "n_epochs_trained": len(vqc.loss_history_),
        }

    except Exception as e:
        logger.error("VQC training failed: %s", str(e))
        result = {
            "train_accuracy": 0.0,
            "test_accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "final_loss": None,
            "status": "failed",
            "error": str(e),
        }

    return result


# =============================================================================
# Statevector trainer: many VQCClassifier fits in lock-step
# =============================================================================


@dataclass(frozen=True)
class VQCTrainingJob:
    """One classifier to train: its encoded training set and its seed.

    Attributes
    ----------
    states : np.ndarray, shape (n_samples, 2**n_qubits)
        Encoded training states ``U(x)|0⟩`` in MSB order, one per sample —
        what :func:`encoding_atlas.analysis.simulate_encoding_statevectors_batch`
        returns for the training features.
    labels : np.ndarray, shape (n_samples,)
        Training labels in ``{0, 1}``, row-aligned with ``states``.
    seed : int
        Seed of the classifier, as ``VQCClassifier(seed=...)``. It fixes the
        initial angles and every epoch's shuffle.
    """

    states: NDArray[np.complexfloating[Any, Any]]
    labels: NDArray[np.intp]
    seed: int


@dataclass
class VQCFit:
    """Outcome of training one :class:`VQCTrainingJob`.

    Attributes
    ----------
    params : np.ndarray, shape (n_var_layers, n_qubits)
        Final angles — ``VQCClassifier.params_`` after ``fit``.
    loss_history : list[float]
        Mean training loss per completed epoch — ``VQCClassifier.loss_history_``.
    status : str
        ``"success"``, ``"diverged"`` (the rule of ``VQCClassifier.fit``) or
        ``"failed"`` (the model produced a non-finite value).
    error : str or None
        Why a ``"failed"`` model failed.
    """

    params: NDArray[np.float64]
    loss_history: list[float] = field(default_factory=list)
    status: str = "success"
    error: Optional[str] = None

    @property
    def final_loss(self) -> Optional[float]:
        """Last epoch's mean loss, or ``None`` before the first epoch."""
        return self.loss_history[-1] if self.loss_history else None


# Jobs whose training sets differ in size share a lock-step only while the
# smaller set is at least this fraction of the larger: past it, the smaller
# jobs would idle through too many steps of every epoch.
_BUCKET_SIZE_RATIO = 0.9


def _size_buckets(sizes: NDArray[np.intp]) -> list[NDArray[np.intp]]:
    """Group job indices into buckets of similar training-set size."""
    order = np.argsort(sizes, kind="stable")
    buckets: list[list[int]] = []
    for index in order:
        if buckets and sizes[buckets[-1][0]] >= _BUCKET_SIZE_RATIO * sizes[index]:
            buckets[-1].append(int(index))
        else:
            buckets.append([int(index)])
    return [np.asarray(bucket, dtype=np.intp) for bucket in buckets]


def _validate_jobs(jobs: Sequence[VQCTrainingJob]) -> int:
    """Check every job and return the common statevector dimension."""
    if len(jobs) == 0:
        raise ValueError("jobs must contain at least one VQCTrainingJob.")
    dims = set()
    for index, job in enumerate(jobs):
        states = np.asarray(job.states)
        labels = np.asarray(job.labels)
        if states.ndim != 2 or states.shape[0] == 0:
            raise ValueError(
                f"jobs[{index}].states must have shape (n_samples, 2**n_qubits) "
                f"with n_samples >= 1, got {states.shape}."
            )
        if labels.shape != (states.shape[0],):
            raise ValueError(
                f"jobs[{index}].labels has shape {labels.shape}; expected "
                f"({states.shape[0]},) to match its states."
            )
        if not np.all((labels == 0) | (labels == 1)):
            raise ValueError(f"jobs[{index}].labels must be in {{0, 1}}.")
        if not np.all(np.isfinite(states)):
            raise ValueError(f"jobs[{index}].states contain non-finite amplitudes.")
        dim = states.shape[1]
        if dim < 2 or dim & (dim - 1):
            raise ValueError(
                f"jobs[{index}].states have {dim} amplitudes, not a power of two >= 2."
            )
        dims.add(dim)
    if len(dims) != 1:
        raise ValueError(
            f"All jobs must share one qubit count; got state dimensions {sorted(dims)}."
        )
    return dims.pop()


def train_vqc_batch(
    jobs: Sequence[VQCTrainingJob],
    *,
    n_var_layers: Optional[int] = None,
    lr: float = 0.01,
    epochs: int = 100,
) -> list[VQCFit]:
    """Train one :class:`VQCClassifier` per job, all in lock-step.

    Each job is trained exactly as ``VQCClassifier(encoding, n_var_layers, lr,
    epochs, seed=job.seed).fit(X, job.labels)`` would train it on features
    whose encoded states are ``job.states``:

    - initial angles ``default_rng(seed).uniform(-π, π, (n_var_layers, n_qubits))``;
    - every epoch, a ``permutation`` of the training set from the same
      generator, then one Adam step per sample;
    - loss ``-y log p - (1 - y) log(1 - p)`` with
      ``p = clip((1 + ⟨Z₀⟩) / 2, 1e-7, 1 - 1e-7)``, whose gradient vanishes
      where the clip is active (autograd's rule for ``clip``);
    - PennyLane's Adam update (``β₁ = 0.9``, ``β₂ = 0.99``, ``ε = 1e-8``,
      bias correction folded into the step size);
    - training stops after an epoch whose mean loss is NaN or above 10.

    Jobs are independent: training them together changes nothing about any
    one of them, so the result does not depend on how jobs are grouped,
    ordered, or batched.

    Parameters
    ----------
    jobs : sequence of VQCTrainingJob
        The classifiers to train. All must share one qubit count.
    n_var_layers : int or None, default=None
        Variational layers, as ``VQCClassifier(n_var_layers=...)``.
    lr : float, default=0.01
        Adam step size.
    epochs : int, default=100
        Maximum number of epochs.

    Returns
    -------
    list[VQCFit]
        One fit per job, in the order of ``jobs``.

    Raises
    ------
    ValueError
        If a job is malformed, jobs differ in qubit count, or a
        hyperparameter is out of range.
    """
    from encoding_atlas.analysis._variational import (
        variational_value_and_gradient_batch,
    )

    if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
    if not (isinstance(lr, (int, float, np.floating)) and np.isfinite(lr) and lr > 0):
        raise ValueError(f"lr must be a positive finite number, got {lr!r}")

    dim = _validate_jobs(jobs)
    n_qubits = dim.bit_length() - 1
    n_jobs = len(jobs)
    n_layers = resolve_n_var_layers(n_var_layers, n_qubits)

    sizes = np.array([len(job.labels) for job in jobs], dtype=np.intp)
    offsets = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.intp)
    table = np.concatenate(
        [np.asarray(job.states, dtype=np.complex128) for job in jobs]
    )
    labels = np.concatenate([np.asarray(job.labels) for job in jobs]).astype(np.int64)

    rngs = [np.random.default_rng(job.seed) for job in jobs]
    thetas = np.empty((n_jobs, n_layers, n_qubits), dtype=np.float64)
    for j, rng in enumerate(rngs):
        thetas[j] = rng.uniform(-np.pi, np.pi, size=(n_layers, n_qubits))

    first_moment = np.zeros_like(thetas)
    second_moment = np.zeros_like(thetas)
    step_count = np.zeros(n_jobs, dtype=np.int64)
    alive = np.ones(n_jobs, dtype=bool)
    fits = [VQCFit(params=thetas[j]) for j in range(n_jobs)]

    one_minus_beta1 = 1 - _ADAM_BETA1
    one_minus_beta2 = 1 - _ADAM_BETA2

    for bucket in _size_buckets(sizes):
        for _epoch in range(epochs):
            members = bucket[alive[bucket]]
            if members.size == 0:
                break
            # Each model draws its shuffle from its own generator, exactly as
            # VQCClassifier.fit does at the top of every epoch it runs.
            longest = int(sizes[members].max())
            order = np.full((members.size, longest), -1, dtype=np.intp)
            for row, j in enumerate(members):
                order[row, : sizes[j]] = offsets[j] + rngs[j].permutation(sizes[j])
            epoch_loss = np.zeros(n_jobs, dtype=np.float64)

            for step in range(longest):
                in_step = order[:, step] >= 0
                active = members[in_step & alive[members]]
                if active.size == 0:
                    continue
                rows = order[in_step & alive[members], step]
                pred, grad_pred = variational_value_and_gradient_batch(
                    table[rows], thetas[active]
                )
                y = labels[rows]

                p = np.clip((pred + 1) / 2, _PROB_CLIP, 1 - _PROB_CLIP)
                loss = -y * np.log(p) - (1 - y) * np.log(1 - p)
                not_clipped = (p != _PROB_CLIP) & (p != 1 - _PROB_CLIP)
                dloss_dpred = ((-y) / p + (1 - y) / (1 - p)) * not_clipped / 2
                grad = dloss_dpred[:, None, None] * grad_pred

                finite = np.isfinite(loss) & np.all(np.isfinite(grad), axis=(1, 2))
                if not np.all(finite):
                    for j in active[~finite]:
                        alive[j] = False
                        fits[j].status = "failed"
                        fits[j].error = "non-finite loss or gradient"
                        fits[j].params = thetas[j].copy()
                    keep = finite
                    active, grad, loss = active[keep], grad[keep], loss[keep]
                    if active.size == 0:
                        continue

                epoch_loss[active] += loss
                step_count[active] += 1
                t = step_count[active].astype(np.float64)
                stepsize = lr * np.sqrt(1 - _ADAM_BETA2**t) / (1 - _ADAM_BETA1**t)
                fm = _ADAM_BETA1 * first_moment[active] + one_minus_beta1 * grad
                sm = _ADAM_BETA2 * second_moment[active] + one_minus_beta2 * grad**2
                first_moment[active] = fm
                second_moment[active] = sm
                thetas[active] = thetas[active] - stepsize[:, None, None] * fm / (
                    np.sqrt(sm) + _ADAM_EPS
                )

            for j in members:
                if not alive[j]:
                    continue
                avg_loss = epoch_loss[j] / sizes[j]
                fits[j].loss_history.append(float(avg_loss))
                if np.isnan(avg_loss) or avg_loss > _MAX_LOSS:
                    alive[j] = False
                    fits[j].status = "diverged"

    for j, fit in enumerate(fits):
        if fit.status != "failed":
            fit.params = thetas[j].copy()
    return fits


def predict_proba_from_states(
    states: NDArray[np.complexfloating[Any, Any]],
    params: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Class probabilities of a trained VQC, as ``VQCClassifier.predict_proba``.

    Parameters
    ----------
    states : np.ndarray, shape (n_samples, 2**n_qubits)
        Encoded states of the samples to classify.
    params : np.ndarray, shape (n_var_layers, n_qubits)
        Trained angles (:attr:`VQCFit.params`).

    Returns
    -------
    np.ndarray, shape (n_samples, 2)
        ``[P(class 0), P(class 1)]`` with ``P(class 1) = clip((1 + ⟨Z₀⟩) / 2, 0, 1)``.
    """
    from encoding_atlas.analysis._variational import variational_expectation_batch

    exp_val = variational_expectation_batch(states, params)
    p1 = np.clip((1 + exp_val) / 2, 0.0, 1.0)
    return np.column_stack([1 - p1, p1])


def predict_from_states(
    states: NDArray[np.complexfloating[Any, Any]],
    params: NDArray[np.floating],
) -> NDArray[np.intp]:
    """Class labels of a trained VQC, as ``VQCClassifier.predict``."""
    proba = predict_proba_from_states(states, params)
    return (proba[:, 1] >= 0.5).astype(np.intp)
