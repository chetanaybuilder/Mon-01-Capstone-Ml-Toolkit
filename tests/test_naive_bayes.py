"""Tests for Naive Bayes."""

import numpy as np

from ml_toolkit.naive_bayes.gaussian_nb import (
    fit_gaussian_nb,
    predict_gaussian_nb,
)


def test_fit_gaussian_nb_calculates_class_statistics_and_priors():
    features = np.array([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]])
    labels = np.array(["a", "a", "b"])

    classes, means, variances, priors = fit_gaussian_nb(features, labels)

    np.testing.assert_array_equal(classes, ["a", "b"])
    np.testing.assert_allclose(means, [[1.0, 3.0], [4.0, 6.0]])
    np.testing.assert_allclose(variances, [[1.0, 1.0], [1e-9, 1e-9]])
    np.testing.assert_allclose(priors, [2 / 3, 1 / 3])


def test_predict_gaussian_nb_classifies_samples_from_separated_classes():
    features = np.array([[0.0], [1.0], [4.0], [5.0]])
    labels = np.array([10, 10, 20, 20])
    model = fit_gaussian_nb(features, labels)

    predictions = predict_gaussian_nb(
        np.array([[0.2], [0.8], [4.2], [4.8]]),
        model,
    )

    np.testing.assert_array_equal(predictions, [10, 10, 20, 20])


def test_predict_gaussian_nb_accounts_for_variance_in_likelihood():
    features = np.array([[-10.0], [10.0], [-0.2], [0.2]])
    labels = np.array([0, 0, 1, 1])
    model = fit_gaussian_nb(features, labels)

    prediction = predict_gaussian_nb(np.array([[0.0]]), model)

    # At the shared mean, the narrower class has a greater Gaussian density.
    np.testing.assert_array_equal(prediction, [1])
