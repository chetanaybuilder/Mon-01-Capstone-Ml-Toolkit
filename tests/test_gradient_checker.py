"""Finite-difference correctness, immutability, and validation tests."""

from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from ml_toolkit.utils.gradient_checker import check_gradient, numerical_gradient

ArrayF64: TypeAlias = NDArray[np.float64]


def _quadratic_loss(values: ArrayF64) -> float:
    """Return a scalar quadratic loss."""
    return float(np.sum(values**2))


def test_numerical_gradient_matches_quadratic_derivative_without_mutating_input() -> None:
    """Centered differences match a quadratic derivative without mutation."""
    parameters = np.array([1.5, -2.0, 0.25])
    original_parameters = parameters.copy()

    gradient = numerical_gradient(_quadratic_loss, parameters)

    np.testing.assert_allclose(gradient, 2 * original_parameters, atol=1e-8)
    np.testing.assert_array_equal(parameters, original_parameters)


def test_check_gradient_returns_small_norm_for_correct_gradient() -> None:
    """The absolute difference norm is small for a correct analytical gradient."""
    parameters = np.array([-1.0, 0.5])
    analytical_gradient = 2 * parameters

    difference = check_gradient(
        _quadratic_loss,
        parameters,
        analytical_gradient,
    )

    assert difference < 1e-8


def test_numerical_gradient_restores_internal_values_when_loss_raises() -> None:
    """A failing loss callback cannot alter the caller's parameters."""
    parameters = np.array([1.0, 2.0])

    def failing_loss(values: ArrayF64) -> float:
        raise RuntimeError(f"expected test failure for {values.size} parameters")

    with pytest.raises(RuntimeError, match="expected test failure"):
        numerical_gradient(failing_loss, parameters)
    np.testing.assert_array_equal(parameters, [1.0, 2.0])


def test_numerical_gradient_accepts_list_and_rejects_invalid_epsilon() -> None:
    """Array-like inputs work, while non-positive perturbations fail."""
    gradient = numerical_gradient(_quadratic_loss, [2.0])
    np.testing.assert_allclose(gradient, [4.0], atol=1e-8)

    with pytest.raises(ValueError, match="epsilon"):
        numerical_gradient(_quadratic_loss, [2.0], epsilon=0)


def test_check_gradient_rejects_wrong_analytical_shape() -> None:
    """The compared gradients must align coordinate by coordinate."""
    with pytest.raises(ValueError, match="same shape"):
        check_gradient(_quadratic_loss, [1.0], [2.0, 2.0])
