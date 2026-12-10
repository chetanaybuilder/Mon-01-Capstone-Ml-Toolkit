"""Tests for optimizer implementations."""

import numpy as np

from ml_toolkit.optimizers.adam import adam
from ml_toolkit.optimizers.gradient_descent import gradient_descent
from ml_toolkit.optimizers.momentum import momentum_optimizer
from ml_toolkit.optimizers.rmsprop import rmsprop


def test_adam_bias_corrects_moments_and_updates_parameters():
    parameters = np.array([1.0])
    gradients = np.array([2.0])
    first_moment = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)

    updated, first_moment, second_moment = adam(
        parameters,
        gradients,
        first_moment,
        second_moment,
        t=1,
        learning_rate=0.1,
    )

    np.testing.assert_allclose(first_moment, [0.2])
    np.testing.assert_allclose(second_moment, [0.004])
    np.testing.assert_allclose(updated, [0.9], atol=1e-8)


def test_gradient_descent_runs_all_steps_and_reduces_quadratic_loss():
    initial_weights = np.array([2.0])
    updated, history = gradient_descent(
        lambda weights: 2 * weights,
        initial_weights,
        learning_rate=0.1,
        steps=25,
    )

    assert len(history) == 25
    assert updated[0] ** 2 < initial_weights[0] ** 2
    assert updated[0] == history[-1][0]
    np.testing.assert_array_equal(initial_weights, [2.0])


def test_momentum_optimizer_runs_all_steps_and_reduces_quadratic_loss():
    initial_weights = np.array([2.0])
    updated, history = momentum_optimizer(
        lambda weights: 2 * weights,
        initial_weights,
        learning_rate=0.1,
        momentum=0.9,
        steps=25,
    )

    assert len(history) == 25
    assert updated[0] ** 2 < initial_weights[0] ** 2
    assert updated[0] == history[-1][0]
    np.testing.assert_array_equal(initial_weights, [2.0])


def test_rmsprop_runs_all_steps_and_reduces_quadratic_loss():
    initial_weights = np.array([2.0])
    updated, history = rmsprop(
        lambda weights: 2 * weights,
        initial_weights,
        learning_rate=0.1,
        steps=10,
    )

    assert len(history) == 10
    assert updated[0] ** 2 < initial_weights[0] ** 2
    assert updated[0] == history[-1][0]
    np.testing.assert_array_equal(initial_weights, [2.0])
