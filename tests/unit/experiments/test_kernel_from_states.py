"""Fidelity kernels from pre-computed statevectors equal the per-entry loops."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from encoding_atlas import get_encoding
from encoding_atlas.analysis._utils import simulate_encoding_statevectors_batch
from experiments.kernel import (
    compute_kernel_matrix,
    compute_kernel_matrix_cross,
    cross_kernel_from_states,
    kernel_matrix_from_states,
)


@pytest.fixture(scope="module")
def data() -> tuple:
    encoding = get_encoding("iqp", n_features=3, reps=2)
    rng = np.random.default_rng(4)
    X_train = rng.uniform(0.0, 2 * np.pi, size=(17, 3))
    X_eval = rng.uniform(0.0, 2 * np.pi, size=(6, 3))
    return encoding, X_train, X_eval


def test_matches_the_per_entry_kernels(data: tuple) -> None:
    encoding, X_train, X_eval = data
    K_loop, states = compute_kernel_matrix(encoding, X_train, return_states=True)
    C_loop = compute_kernel_matrix_cross(encoding, X_train, X_eval, train_states=states)
    S_train = simulate_encoding_statevectors_batch(encoding, X_train)
    S_eval = simulate_encoding_statevectors_batch(encoding, X_eval)
    assert_allclose(kernel_matrix_from_states(S_train), K_loop, atol=1e-14)
    assert_allclose(cross_kernel_from_states(S_eval, S_train), C_loop, atol=1e-14)


def test_structure(data: tuple) -> None:
    encoding, X_train, X_eval = data
    S_train = simulate_encoding_statevectors_batch(encoding, X_train)
    K = kernel_matrix_from_states(S_train)
    assert np.array_equal(K, K.T)  # exact, not approximate
    assert np.all(np.diag(K) == 1.0)
    assert K.min() >= 0.0 and K.max() <= 1.0
    C = cross_kernel_from_states(
        simulate_encoding_statevectors_batch(encoding, X_eval), S_train
    )
    assert C.shape == (6, 17)
    assert C.min() >= 0.0 and C.max() <= 1.0


def test_validation() -> None:
    with pytest.raises(ValueError, match="2-D"):
        kernel_matrix_from_states(np.ones(4, dtype=complex))
    with pytest.raises(ValueError, match="equal state"):
        cross_kernel_from_states(
            np.ones((2, 4), dtype=complex), np.ones((3, 8), dtype=complex)
        )
