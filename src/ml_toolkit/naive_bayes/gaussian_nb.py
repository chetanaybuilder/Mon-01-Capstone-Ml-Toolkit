"""Gaussian Naive Bayes statistics and log-posterior predictions.

The class-conditional feature densities are diagonal Gaussians. Public exports:
``fit_gaussian_nb`` and ``predict_gaussian_nb``.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ArrayF64: TypeAlias = NDArray[np.float64]
ArrayAny: TypeAlias = NDArray[np.generic]
Model: TypeAlias = tuple[ArrayAny, ArrayF64, ArrayF64, ArrayF64]
VARIANCE_EPS: float = 1e-9


def _features(X: ArrayLike, name: str) -> ArrayF64:
    """Convert a feature matrix to finite float64 values."""
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array.")
    if matrix.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")
    return matrix


def fit_gaussian_nb(X: ArrayLike, y: ArrayLike) -> Model:
    """Estimate per-class Gaussian means, variances, and empirical priors.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
        Finite training features.
    y : array_like, shape (n_samples,)
        Class labels.

    Returns
    -------
    tuple
        ``(classes, means, variances, priors)`` ordered by ``np.unique``.

    Raises
    ------
    ValueError
        If inputs are empty, malformed, or have inconsistent sample counts.

    Math
    ----
    For each class ``c``, estimate feature means and population variances,
    add ``VARIANCE_EPS``, and use ``count(c) / n_samples`` as the prior.
    """
    matrix = _features(X, "X")
    labels = np.asarray(y)
    if matrix.shape[0] == 0:
        raise ValueError("X must contain at least one sample.")
    if labels.ndim != 1:
        raise ValueError("y must be a one-dimensional array.")
    if labels.size != matrix.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")
    if np.issubdtype(labels.dtype, np.number) and not np.all(np.isfinite(labels)):
        raise ValueError("numeric labels must contain only finite values.")

    classes = np.unique(labels)
    if classes.size == 0:
        raise ValueError("y must contain at least one class.")

    means = np.empty((classes.size, matrix.shape[1]), dtype=np.float64)
    variances = np.empty_like(means)
    priors = np.empty(classes.size, dtype=np.float64)
    for index, cls in enumerate(classes):
        class_data = matrix[labels == cls]
        # A tiny positive floor prevents zero-variance features from dividing
        # by zero in the Gaussian log-density.
        means[index] = np.mean(class_data, axis=0)
        variances[index] = np.var(class_data, axis=0) + VARIANCE_EPS
        priors[index] = class_data.shape[0] / matrix.shape[0]

    return classes, means, variances, priors


def predict_gaussian_nb(X: ArrayLike, model: Model) -> ArrayAny:
    """Predict labels using Gaussian feature log-likelihoods and class priors.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
        Finite samples to classify.
    model : tuple
        The four arrays returned by :func:`fit_gaussian_nb`.

    Returns
    -------
    ndarray
        Predicted labels with shape ``(n_samples,)``.

    Raises
    ------
    ValueError
        If the features or model arrays have invalid shapes or values.

    Math
    ----
    Select the class maximizing ``log(prior) + sum(log Gaussian density)``.
    Summing log probabilities avoids underflow from multiplying densities.
    """
    matrix = _features(X, "X")
    if not isinstance(model, tuple) or len(model) != 4:
        raise ValueError("model must be the four-array tuple returned by fit_gaussian_nb.")
    classes = np.asarray(model[0])
    means = np.asarray(model[1], dtype=np.float64)
    variances = np.asarray(model[2], dtype=np.float64)
    priors = np.asarray(model[3], dtype=np.float64)
    if classes.ndim != 1 or classes.size == 0:
        raise ValueError("model classes must be a non-empty one-dimensional array.")
    if (
        means.ndim != 2
        or variances.shape != means.shape
        or means.shape[0] != classes.size
    ):
        raise ValueError("model means and variances must have shape (n_classes, n_features).")
    if priors.shape != (classes.size,):
        raise ValueError("model priors must have shape (n_classes,).")
    if matrix.shape[1] != means.shape[1]:
        raise ValueError("X must have the same number of features as the fitted model.")
    if not all(np.all(np.isfinite(array)) for array in (means, variances, priors)):
        raise ValueError("model statistics must contain only finite values.")
    if np.any(variances <= 0):
        raise ValueError("model variances must be greater than zero.")
    if np.any(priors <= 0):
        raise ValueError("model priors must be greater than zero.")
    if np.any(priors > 1) or not np.isclose(np.sum(priors), 1.0):
        raise ValueError("model priors must be probabilities that sum to one.")

    predictions: list[object] = []
    for sample in matrix:
        log_posteriors = np.empty(classes.size, dtype=np.float64)
        for index in range(classes.size):
            difference = sample - means[index]
            log_likelihood = -0.5 * np.sum(
                np.log(2 * np.pi * variances[index])
                + difference**2 / variances[index]
            )
            log_posteriors[index] = log_likelihood + np.log(priors[index])
        predictions.append(classes[np.argmax(log_posteriors)])

    return np.asarray(predictions, dtype=classes.dtype)
