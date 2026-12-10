"""Principal component analysis through covariance eigendecomposition.

Data are centered before forming the covariance matrix; leading eigenvectors
provide an orthogonal projection basis. Public exports: ``fit_pca``,
``transform_pca``, and ``fit_transform_pca``.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ArrayF64: TypeAlias = NDArray[np.float64]


def _feature_matrix(X: ArrayLike, name: str) -> ArrayF64:
    """Convert and validate a finite, two-dimensional feature matrix."""
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array.")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one sample and feature.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")
    return matrix


def fit_pca(
    X: ArrayLike,
    n_components: int,
) -> tuple[ArrayF64, ArrayF64, ArrayF64, ArrayF64]:
    """Fit PCA using the covariance matrix's symmetric eigensolver.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
        Input observations.
    n_components : int
        Number of leading principal components to retain.

    Returns
    -------
    tuple of ndarray
        Feature mean, components, selected eigenvalues, and selected
        explained-variance ratios.

    Raises
    ------
    ValueError
        If the data are invalid, contain fewer than two samples, or the
        component count is outside ``[1, n_features]``.

    Math
    ----
    With centered data ``Xc = X - mean``, compute
    ``C = cov(Xc)`` and solve ``C v = lambda v``. Select eigenvectors in
    descending eigenvalue order.
    """
    matrix = _feature_matrix(X, "X")
    if matrix.shape[0] < 2:
        raise ValueError("X must contain at least two samples.")
    if (
        isinstance(n_components, bool)
        or not isinstance(n_components, (int, np.integer))
        or not 1 <= n_components <= matrix.shape[1]
    ):
        raise ValueError("n_components must be an integer in [1, n_features].")

    mean = np.mean(matrix, axis=0)
    # Centering makes the covariance describe variation around the data mean.
    centered = matrix - mean
    covariance = np.atleast_2d(np.cov(centered, rowvar=False))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[sorted_indices], 0.0)
    eigenvectors = eigenvectors[:, sorted_indices]

    components = eigenvectors[:, :n_components]
    explained_variance = eigenvalues[:n_components]
    total_variance = np.sum(eigenvalues)
    # Constant datasets have no variance to explain; return zero ratios rather
    # than producing NaNs from division by zero.
    if total_variance == 0:
        explained_variance_ratio = np.zeros_like(explained_variance)
    else:
        explained_variance_ratio = explained_variance / total_variance

    return mean, components, explained_variance, explained_variance_ratio


def transform_pca(
    X: ArrayLike,
    mean: ArrayLike,
    components: ArrayLike,
) -> ArrayF64:
    """Center samples with a fitted mean and project onto fitted components.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
        New observations to project.
    mean : array_like, shape (n_features,)
        Mean vector from the training data.
    components : array_like, shape (n_features, n_components)
        Fitted projection directions.

    Returns
    -------
    ndarray
        Projected samples with shape ``(n_samples, n_components)``.

    Raises
    ------
    ValueError
        If inputs are non-finite or have incompatible dimensions.

    Math
    ----
    ``Z = (X - mean) @ components``.
    """
    matrix = _feature_matrix(X, "X")
    mean_array = np.asarray(mean, dtype=np.float64)
    component_array = np.asarray(components, dtype=np.float64)
    if mean_array.ndim != 1 or mean_array.size == 0:
        raise ValueError("mean must be a non-empty one-dimensional array.")
    if component_array.ndim != 2 or component_array.shape[1] == 0:
        raise ValueError("components must be a two-dimensional array with columns.")
    if matrix.shape[1] != mean_array.size or component_array.shape[0] != mean_array.size:
        raise ValueError("X, mean, and components must have matching feature dimensions.")
    if not np.all(np.isfinite(mean_array)) or not np.all(np.isfinite(component_array)):
        raise ValueError("mean and components must contain only finite values.")

    # Reuse the training mean so held-out data are projected in the same frame.
    return (matrix - mean_array) @ component_array


def fit_transform_pca(
    X: ArrayLike,
    n_components: int,
) -> tuple[ArrayF64, ArrayF64, ArrayF64, ArrayF64, ArrayF64]:
    """Fit PCA and return the projection together with fitted quantities.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
        Input observations.
    n_components : int
        Number of principal components to retain.

    Returns
    -------
    tuple of ndarray
        Projected data, mean, components, explained variances, and ratios.

    Raises
    ------
    ValueError
        If ``X`` or ``n_components`` is invalid; see :func:`fit_pca`.

    Math
    ----
    This composes :func:`fit_pca` and :func:`transform_pca`.
    """
    mean, components, explained_variance, explained_variance_ratio = fit_pca(
        X, n_components
    )
    transformed = transform_pca(X, mean, components)
    return (
        transformed,
        mean,
        components,
        explained_variance,
        explained_variance_ratio,
    )
