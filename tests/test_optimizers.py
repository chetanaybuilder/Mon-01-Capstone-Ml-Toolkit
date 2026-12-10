"""Behavior and input-validation tests for each optimizer implementation."""

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from ml_toolkit import adam, gradient_descent, momentum_optimizer, rmsprop

ArrayF64: TypeAlias = NDArray[np.float64]
OptimizerFunction: TypeAlias = Callable[..., tuple[ArrayF64, list[ArrayF64]]]


def _quadratic_gradient(weights: ArrayF64) -> ArrayF64:
    """Return the gradient of ``sum(weights**2)``."""
    return 2 * weights


def _identity_gradient(weights: ArrayF64) -> ArrayF64:
    """Return weights as a shape-valid gradient for guard tests."""
    return weights.copy()


def test_adam_bias_corrects_moments_and_updates_parameters() -> None:
    """The first Adam step removes zero-initialization bias."""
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


def test_gradient_descent_runs_all_steps_and_reduces_quadratic_loss() -> None:
    """Gradient descent records each step and leaves its input untouched."""
    initial_weights = np.array([2.0])
    updated, history = gradient_descent(
        _quadratic_gradient,
        initial_weights,
        learning_rate=0.1,
        steps=25,
    )

    assert len(history) == 25
    assert updated[0] ** 2 < initial_weights[0] ** 2
    assert updated[0] == history[-1][0]
    np.testing.assert_array_equal(initial_weights, [2.0])


def test_momentum_optimizer_runs_all_steps_and_reduces_quadratic_loss() -> None:
    """Momentum records each step and decreases a simple quadratic."""
    initial_weights = np.array([2.0])
    updated, history = momentum_optimizer(
        _quadratic_gradient,
        initial_weights,
        learning_rate=0.1,
        momentum=0.9,
        steps=25,
    )

    assert len(history) == 25
    assert updated[0] ** 2 < initial_weights[0] ** 2
    assert updated[0] == history[-1][0]
    np.testing.assert_array_equal(initial_weights, [2.0])


def test_rmsprop_runs_all_steps_and_reduces_quadratic_loss() -> None:
    """RMSProp records each step and decreases a simple quadratic."""
    initial_weights = np.array([2.0])
    updated, history = rmsprop(
        _quadratic_gradient,
        initial_weights,
        learning_rate=0.1,
        steps=10,
    )

    assert len(history) == 10
    assert updated[0] ** 2 < initial_weights[0] ** 2
    assert updated[0] == history[-1][0]
    np.testing.assert_array_equal(initial_weights, [2.0])


@pytest.mark.parametrize(
    "optimizer,kwargs",
    [
        (gradient_descent, {"learning_rate": 0.0}),
        (momentum_optimizer, {"momentum": 1.0}),
        (rmsprop, {"beta": -0.1}),
    ],
)
def test_optimizers_reject_invalid_hyperparameters(
    optimizer: OptimizerFunction, kwargs: dict[str, float]
) -> None:
    """Invalid update settings fail explicitly before optimization."""
    with pytest.raises(ValueError):
        optimizer(_identity_gradient, np.array([1.0]), **kwargs)


def test_optimizer_rejects_gradient_shape_mismatch() -> None:
    """A malformed gradient cannot broadcast into a silent wrong update."""

    def wrong_shape_gradient(weights: ArrayF64) -> ArrayF64:
        return np.ones(weights.size + 1, dtype=np.float64)

    with pytest.raises(ValueError, match="weights' shape"):
        gradient_descent(wrong_shape_gradient, [1.0], steps=1)


def test_adam_rejects_nonmatching_state_shapes() -> None:
    """Adam requires parameter, gradient, and moment arrays to align."""
    with pytest.raises(ValueError, match="identical shapes"):
        adam(np.array([1.0]), np.array([1.0]), np.zeros(2), np.zeros(1), t=1)


def test_adam_rejects_negative_second_moment_state() -> None:
    """A second moment cannot be negative before the square root."""
    with pytest.raises(ValueError, match="non-negative"):
        adam(np.array([1.0]), np.array([1.0]), np.zeros(1), np.array([-0.1]), t=1)
