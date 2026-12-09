"""Tests for gradient checking utilities."""

import numpy as np

from ml_toolkit.utils.gradient_checker import check_gradient, numerical_gradient


def test_numerical_gradient_matches_quadratic_derivative_without_mutating_input():
    parameters = np.array([1.5, -2.0, 0.25])
    original_parameters = parameters.copy()

    def loss(values):
        return np.sum(values ** 2)

    gradient = numerical_gradient(loss, parameters)

    np.testing.assert_allclose(gradient, 2 * original_parameters, atol=1e-8)
    np.testing.assert_array_equal(parameters, original_parameters)


def test_check_gradient_returns_small_norm_for_correct_gradient():
    parameters = np.array([-1.0, 0.5])
    analytical_gradient = 2 * parameters

    difference = check_gradient(
        lambda values: np.sum(values ** 2),
        parameters,
        analytical_gradient,
    )

    assert difference < 1e-8
