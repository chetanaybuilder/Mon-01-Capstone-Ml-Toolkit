"""Tests for PCA."""

import numpy as np
import ml_toolkit

from ml_toolkit.decomposition.pca import (
    fit_pca,
    fit_transform_pca,
    transform_pca,
)


def test_ml_toolkit_import_exposes_public_pca_api():
    assert ml_toolkit.fit_pca is fit_pca
    assert ml_toolkit.__version__ == "0.1.0"


def test_fit_pca_returns_principal_components_in_descending_variance_order():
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


def test_transform_pca_projects_centered_samples_to_requested_dimensions():
    features = np.array(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]]
    )
    mean, components, _, _ = fit_pca(features, n_components=1)

    transformed = transform_pca(features, mean, components)

    assert transformed.shape == (4, 1)
    np.testing.assert_allclose(np.mean(transformed, axis=0), [0.0], atol=1e-12)


def test_fit_transform_pca_returns_projection_and_fitted_parameters():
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
