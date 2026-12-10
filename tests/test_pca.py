"""Mathematical, shape, and input-validation tests for PCA."""

from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

import ml_toolkit

from ml_toolkit.decomposition.pca import (
    fit_pca,
    fit_transform_pca,
    transform_pca,
)

ArrayF64: TypeAlias = NDArray[np.float64]


def test_ml_toolkit_import_exposes_public_pca_api() -> None:
    """The package root re-exports the fitted PCA functions."""
    assert ml_toolkit.fit_pca is fit_pca
    assert ml_toolkit.__version__ == "0.1.0"


def test_fit_pca_returns_principal_components_in_descending_variance_order() -> None:
    """Principal components are orthonormal and ordered by eigenvalue."""
    features = np.array(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]]
    )

    mean, components, explained_variance, variance_ratio = fit_pca(
        features,
        n_components=2,
    )

    np.testing.assert_allclose(mean, [0.0, 0.0])
    np.testing.assert_allclose(components.T @ components, np.eye(2), atol=1e-12)
    assert explained_variance[0] >= explained_variance[1]
    assert np.all(explained_variance > 0)
    np.testing.assert_allclose(np.sum(variance_ratio), 1.0)


def test_transform_pca_projects_centered_samples_to_requested_dimensions() -> None:
    """Projection centers data and returns the selected feature dimension."""
    features = np.array(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]]
    )
    mean, components, _, _ = fit_pca(features, n_components=1)

    transformed = transform_pca(features, mean, components)

    assert transformed.shape == (4, 1)
    np.testing.assert_allclose(np.mean(transformed, axis=0), [0.0], atol=1e-12)


def test_fit_transform_pca_returns_projection_and_fitted_parameters() -> None:
    """Combined fit and transform returns reusable fitted values."""
    features = np.array(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]]
    )

    transformed, mean, components, explained_variance, variance_ratio = (
        fit_transform_pca(features, n_components=1)
    )

    np.testing.assert_allclose(
        transformed,
        transform_pca(features, mean, components),
    )
    assert components.shape == (2, 1)
    assert explained_variance.shape == (1,)
    assert variance_ratio.shape == (1,)
    assert variance_ratio[0] > 0.9


def test_pca_handles_single_feature_covariance() -> None:
    """A scalar covariance is normalized to a one-by-one matrix."""
    features = np.array([[1.0], [2.0], [3.0]])

    mean, components, variance, ratio = fit_pca(features, n_components=1)

    assert components.shape == (1, 1)
    np.testing.assert_allclose(mean, [2.0])
    np.testing.assert_allclose(variance, [1.0])
    np.testing.assert_allclose(ratio, [1.0])


def test_pca_returns_zero_ratio_for_constant_features() -> None:
    """Zero-total-variance data do not generate NaN explained ratios."""
    _, _, variance, ratio = fit_pca(np.ones((3, 2)), n_components=1)

    np.testing.assert_array_equal(variance, [0.0])
    np.testing.assert_array_equal(ratio, [0.0])


@pytest.mark.parametrize(
    "features,n_components",
    [
        (np.array([[1.0, 2.0]]), 1),
        (np.ones((2, 2)), 0),
        (np.ones((2, 2)), 3),
        (np.array([[1.0, np.nan], [2.0, 3.0]]), 1),
    ],
)
def test_fit_pca_rejects_invalid_inputs(
    features: ArrayF64, n_components: int
) -> None:
    """Invalid sample counts, component counts, and non-finite inputs fail."""
    with pytest.raises(ValueError):
        fit_pca(features, n_components)


def test_transform_pca_rejects_feature_dimension_mismatch() -> None:
    """Projection requires feature dimensions consistent with the fitted basis."""
    with pytest.raises(ValueError, match="matching feature dimensions"):
        transform_pca(np.ones((2, 3)), np.zeros(2), np.ones((2, 1)))
