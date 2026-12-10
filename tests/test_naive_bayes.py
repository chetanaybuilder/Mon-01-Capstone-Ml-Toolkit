"""Statistics, prediction, and validation tests for Gaussian Naive Bayes."""

from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from ml_toolkit.naive_bayes.gaussian_nb import (
    fit_gaussian_nb,
    predict_gaussian_nb,
)

ArrayF64: TypeAlias = NDArray[np.float64]


def test_fit_gaussian_nb_calculates_class_statistics_and_priors() -> None:
    """Fitting computes per-class moments and empirical class priors."""
    features = np.array([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]])
    labels = np.array(["a", "a", "b"])

    classes, means, variances, priors = fit_gaussian_nb(features, labels)

    np.testing.assert_array_equal(classes, ["a", "b"])
    np.testing.assert_allclose(means, [[1.0, 3.0], [4.0, 6.0]])
    np.testing.assert_allclose(variances, [[1.0, 1.0], [1e-9, 1e-9]])
    np.testing.assert_allclose(priors, [2 / 3, 1 / 3])


def test_predict_gaussian_nb_classifies_samples_from_separated_classes() -> None:
    """Log-posterior argmax classifies separated observations."""
    features = np.array([[0.0], [1.0], [4.0], [5.0]])
    labels = np.array([10, 10, 20, 20])
    model = fit_gaussian_nb(features, labels)

    predictions = predict_gaussian_nb(
        np.array([[0.2], [0.8], [4.2], [4.8]]),
        model,
    )

    np.testing.assert_array_equal(predictions, [10, 10, 20, 20])


def test_predict_gaussian_nb_accounts_for_variance_in_likelihood() -> None:
    """At a shared mean, the narrower Gaussian has greater density."""
    features = np.array([[-10.0], [10.0], [-0.2], [0.2]])
    labels = np.array([0, 0, 1, 1])
    model = fit_gaussian_nb(features, labels)

    prediction = predict_gaussian_nb(np.array([[0.0]]), model)

    # At the shared mean, the narrower class has a greater Gaussian density.
    np.testing.assert_array_equal(prediction, [1])


@pytest.mark.parametrize(
    "features,labels",
    [
        (np.empty((0, 1)), np.array([], dtype=int)),
        (np.ones((2, 1)), np.array([0])),
        (np.ones((2, 1)), np.array([[0], [1]])),
        (np.array([[1.0], [np.inf]]), np.array([0, 1])),
        (np.ones((2, 1)), np.array([0.0, np.nan])),
    ],
)
def test_fit_gaussian_nb_rejects_invalid_training_data(
    features: ArrayF64, labels: ArrayLike
) -> None:
    """Empty, mismatched, malformed, and non-finite inputs are rejected."""
    with pytest.raises(ValueError):
        fit_gaussian_nb(features, labels)


def test_predict_gaussian_nb_rejects_feature_count_mismatch() -> None:
    """Prediction feature dimensions must match the fitted statistics."""
    model = fit_gaussian_nb(np.array([[0.0], [1.0]]), np.array([0, 1]))

    with pytest.raises(ValueError, match="same number of features"):
        predict_gaussian_nb(np.ones((1, 2)), model)


def test_predict_gaussian_nb_rejects_invalid_prior_distribution() -> None:
    """Externally modified model priors must still form a distribution."""
    fitted = fit_gaussian_nb(np.array([[0.0], [1.0]]), np.array([0, 1]))
    model = (*fitted[:3], np.array([0.2, 0.2]))

    with pytest.raises(ValueError, match="sum to one"):
        predict_gaussian_nb(np.array([[0.5]]), model)
