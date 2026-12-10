"""Centered finite differences and analytical-gradient comparison utilities.

The checker uses ``(f(x+eps)-f(x-eps))/(2*eps)`` coordinate-wise.
Public exports: ``numerical_gradient`` and ``check_gradient``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ArrayF64: TypeAlias = NDArray[np.float64]
LossFunction: TypeAlias = Callable[[ArrayF64], float]
EPS: float = 1e-5


def _loss_value(loss_function: LossFunction, parameters: ArrayF64) -> float:
    """Evaluate the scalar loss and reject invalid callback results."""
    value = np.asarray(loss_function(parameters.copy()))
    if value.ndim != 0:
        raise ValueError("loss_function must return a scalar.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("loss_function must return a finite scalar.")
    return result


def numerical_gradient(
    loss_function: LossFunction,
    parameters: ArrayLike,
    epsilon: float = EPS,
) -> ArrayF64:
    """Estimate the gradient with centered coordinate-wise finite differences.

    Parameters
    ----------
    loss_function : callable
        Function returning a scalar loss for a one-dimensional parameter array.
    parameters : array_like, shape (n_parameters,)
        Point at which the gradient is estimated; never modified.
    epsilon : float, default=1e-5
        Positive coordinate perturbation.

    Returns
    -------
    ndarray
        Numerical gradient with the same shape as ``parameters``.

    Raises
    ------
    ValueError
        If parameters, epsilon, or a loss result is invalid.

    Math
    ----
    The centered difference has second-order truncation error in epsilon:
    ``df/dx_i ~= (f(x+eps*e_i)-f(x-eps*e_i))/(2*eps)``.
    """
    values = np.asarray(parameters, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("parameters must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("parameters must contain only finite values.")
    if not callable(loss_function):
        raise ValueError("loss_function must be callable.")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and greater than zero.")

    # Work on a private copy: integer/list inputs and callback exceptions cannot
    # mutate the caller's parameters.
    working = values.copy()
    gradients = np.empty_like(working)
    for index in range(working.size):
        original = working[index]
        working[index] = original + epsilon
        loss_plus = _loss_value(loss_function, working)
        working[index] = original - epsilon
        loss_minus = _loss_value(loss_function, working)
        gradients[index] = (loss_plus - loss_minus) / (2 * epsilon)
        working[index] = original

    return gradients


def check_gradient(
    loss_function: LossFunction,
    parameters: ArrayLike,
    analytical_gradient: ArrayLike,
) -> float:
    """Return the absolute Euclidean norm between analytical and numeric gradients.

    Parameters
    ----------
    loss_function : callable
        Scalar loss used by :func:`numerical_gradient`.
    parameters : array_like
        One-dimensional parameter values.
    analytical_gradient : array_like
        Independently computed gradient with matching shape.

    Returns
    -------
    float
        ``norm(analytical_gradient - numerical_gradient)``.

    Raises
    ------
    ValueError
        If the analytical gradient has an incompatible shape or non-finite values.

    Math
    ----
    This is an absolute L2 difference, not a relative error.
    """
    parameters_array = np.asarray(parameters, dtype=np.float64)
    analytical = np.asarray(analytical_gradient, dtype=np.float64)
    if analytical.shape != parameters_array.shape:
        raise ValueError("analytical_gradient must have the same shape as parameters.")
    if not np.all(np.isfinite(analytical)):
        raise ValueError("analytical_gradient must contain only finite values.")
    numerical = numerical_gradient(loss_function, parameters_array)
    return float(np.linalg.norm(analytical - numerical))
