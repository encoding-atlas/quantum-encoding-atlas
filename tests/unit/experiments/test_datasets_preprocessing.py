"""Dataset loading and per-split preprocessing.

``load_dataset`` must be byte-for-byte what it was (published Stage 6a.5 and
scaling-scan results were produced with it); ``load_raw_dataset`` +
``preprocess_split`` must never let an evaluation row influence a transform.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from experiments.datasets import (
    AVAILABLE_DATASETS,
    DATASET_N_FEATURES,
    load_dataset,
    load_raw_dataset,
    preprocess_split,
)

PI = math.pi
RANGES = [(0.0, PI / 4), (0.0, PI), (0.0, 2 * PI)]


def _original_load_dataset(name: str, seed: int, max_samples: int | None):
    """``load_dataset`` as it was implemented before per-split preprocessing.

    Real-world datasets are rebuilt from scikit-learn directly (projected by
    ``PCA(4, random_state=42).fit_transform`` on the whole dataset), then
    subsampled and min-max scaled into [0, 2π] — the original steps in their
    original order. The synthetic generators are unchanged code.
    """
    from sklearn import datasets as skd
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split

    from experiments import datasets as ds

    n = 200 if max_samples is None else min(200, max_samples)
    synthetic = {
        "moons": ds._load_moons,
        "circles": ds._load_circles,
        "linear": ds._load_linear,
        "xor": ds._load_xor,
    }
    if name in synthetic:
        X, y = synthetic[name](n, seed)
    elif name == "iris":
        data = skd.load_iris()
        X, y = data.data[:, :4], (data.target != 0).astype(np.intp)
    else:
        if name == "wine":
            data = skd.load_wine()
            X_full, y = data.data, (data.target != 0).astype(np.intp)
        elif name == "breast_cancer":
            data = skd.load_breast_cancer()
            X_full, y = data.data, data.target.astype(np.intp)
        else:
            data = skd.load_digits()
            mask = (data.target == 0) | (data.target == 1)
            X_full, y = data.data[mask], data.target[mask].astype(np.intp)
        X = PCA(n_components=4, random_state=42).fit_transform(X_full)
    if max_samples is not None and len(X) > max_samples:
        X, _, y, _ = train_test_split(
            X, y, train_size=max_samples, stratify=y, random_state=seed
        )
    lo, hi = X.min(axis=0, keepdims=True), X.max(axis=0, keepdims=True)
    scale = np.where(hi - lo == 0, 1.0, hi - lo)
    return ((X - lo) / scale) * (2 * np.pi - 0.0) + 0.0, y


class TestLoadDatasetUnchanged:
    """Stage 6a.5 and the scaling scan were produced with load_dataset; its
    output must stay exactly what the original algorithm computes."""

    @pytest.mark.parametrize("name", AVAILABLE_DATASETS)
    @pytest.mark.parametrize(
        ("seed", "max_samples"), [(42, None), (44, None), (42, 20), (47, 60)]
    )
    def test_identical_to_the_original_algorithm(
        self, name: str, seed: int, max_samples: int | None
    ) -> None:
        X, y = load_dataset(name, seed=seed, max_samples=max_samples)
        X_ref, y_ref = _original_load_dataset(name, seed, max_samples)
        assert np.array_equal(y, y_ref)
        assert np.array_equal(X, X_ref)


class TestLoadRawDataset:
    @pytest.mark.parametrize("name", AVAILABLE_DATASETS)
    def test_same_rows_as_load_dataset(self, name: str) -> None:
        X_raw, y_raw = load_raw_dataset(name, seed=44)
        X, y = load_dataset(name, seed=44)
        assert np.array_equal(y_raw, y)
        assert X_raw.shape[0] == X.shape[0]
        if name in {"wine", "breast_cancer", "digits_01"}:
            assert X_raw.shape[1] > DATASET_N_FEATURES[name]  # not projected
        else:
            assert X_raw.shape[1] == DATASET_N_FEATURES[name]
            assert not np.allclose(X_raw.min(axis=0), 0.0)  # not scaled

    def test_subsampling(self) -> None:
        X, y = load_raw_dataset("breast_cancer", seed=3, max_samples=40)
        assert X.shape == (40, 30)
        assert abs(y.mean() - load_raw_dataset("breast_cancer")[1].mean()) < 0.05

    def test_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_raw_dataset("nope")


class TestPreprocessSplit:
    @pytest.fixture(scope="class")
    def wine(self) -> tuple[np.ndarray, np.ndarray]:
        X, _ = load_raw_dataset("wine")
        return X[:120], X[120:]

    @pytest.mark.parametrize("name", AVAILABLE_DATASETS)
    def test_training_rows_fill_each_range_exactly(self, name: str) -> None:
        X, _ = load_raw_dataset(name, seed=42)
        out = preprocess_split(name, X[::2], X[1::2], RANGES)
        assert len(out) == len(RANGES)
        for (low, high), (train, evaluation) in zip(RANGES, out):
            assert train.shape == (X[::2].shape[0], DATASET_N_FEATURES[name])
            assert evaluation.shape == (X[1::2].shape[0], DATASET_N_FEATURES[name])
            assert_allclose(train.min(axis=0), low, atol=1e-12)
            assert_allclose(train.max(axis=0), high, atol=1e-12)

    def test_ranges_are_rescalings_of_one_another(self, wine) -> None:
        (a_train, a_eval), (b_train, b_eval), _ = preprocess_split(
            "wine", *wine, RANGES
        )
        assert_allclose(b_train, a_train * 4, atol=1e-12)
        assert_allclose(b_eval, a_eval * 4, atol=1e-12)

    def test_evaluation_rows_do_not_influence_any_transform(self, wine) -> None:
        """Replacing every evaluation row leaves the training features — and so
        the fitted PCA and scaler — bit-for-bit unchanged."""
        train, evaluation = wine
        rng = np.random.default_rng(0)
        perturbed = evaluation * rng.uniform(0.1, 10.0, size=evaluation.shape) + 1e3
        for (t1, _), (t2, _) in zip(
            preprocess_split("wine", train, evaluation, RANGES),
            preprocess_split("wine", train, perturbed, RANGES),
        ):
            assert np.array_equal(t1, t2)

    def test_evaluation_rows_are_transformed_independently(self, wine) -> None:
        """Each evaluation row's features depend on the training rows and on
        itself only — never on other evaluation rows."""
        train, evaluation = wine
        full = preprocess_split("wine", train, evaluation, RANGES)
        half = preprocess_split("wine", train, evaluation[:10], RANGES)
        for (_, e_full), (_, e_half) in zip(full, half):
            assert_allclose(e_half, e_full[:10], atol=1e-12)

    def test_evaluation_features_may_leave_the_range(self, wine) -> None:
        train, evaluation = wine
        ((_, e),) = preprocess_split("wine", train, evaluation + 1e6, [(0.0, PI)])
        assert e.max() > PI

    def test_pca_is_fitted_on_training_rows(self, wine) -> None:
        from sklearn.decomposition import PCA

        train, evaluation = wine
        ((t, e),) = preprocess_split("wine", train, evaluation, [(0.0, 1.0)])
        pca = PCA(n_components=4, random_state=42).fit(train)
        ptrain, peval = pca.transform(train), pca.transform(evaluation)
        lo, span = ptrain.min(axis=0), ptrain.max(axis=0) - ptrain.min(axis=0)
        assert_allclose(t, (ptrain - lo) / span, atol=1e-12)
        assert_allclose(e, (peval - lo) / span, atol=1e-12)

    def test_validation(self, wine) -> None:
        train, evaluation = wine
        with pytest.raises(ValueError, match="Unknown dataset"):
            preprocess_split("nope", train, evaluation, RANGES)
        with pytest.raises(ValueError, match="same number of features"):
            preprocess_split("wine", train, evaluation[:, :5], RANGES)
        with pytest.raises(ValueError, match="should have 4 features"):
            preprocess_split("iris", train, evaluation, RANGES)
        with pytest.raises(ValueError):
            preprocess_split("iris", np.ones((5, 4)), np.ones((2, 4)), [(1.0, 0.0)])
