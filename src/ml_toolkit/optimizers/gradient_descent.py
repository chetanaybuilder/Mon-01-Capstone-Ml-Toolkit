"""Full-batch gradient descent with per-step parameter history.

The update is ``weights -= learning_rate * gradient_fn(weights)``.
Public exports: :func:`gradient_descent`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ArrayF64: TypeAlias = NDArray[np.float64]
GradientFunction: TypeAlias = Callable[[ArrayF64], ArrayLike]


def gradient_descent(
    gradient_fn: GradientFunction,
    initial_weights: ArrayLike,
    learning_rate: float = 0.1,
    steps: int = 100,
) -> tuple[ArrayF64, list[ArrayF64]]:
    """Minimize an objective using repeated gradient updates.

    Parameters
    ----------
    gradient_fn : callable
        Maps the current weight array to its gradient.
    initial_weights : array_like
        Initial parameter values; the input is not modified.
    learning_rate : float, default=0.1
        Positive step size.
    steps : int, default=100
        Non-negative number of updates.

    Returns
    -------
    tuple
        Final weights and a list containing a copy after each update.

    Raises
    ------
    ValueError
        If the input, gradient, or optimization settings are invalid.

    Math
    ----
    ``theta[t+1] = theta[t] - learning_rate * gradient_fn(theta[t])``.
    """
    weights = np.asarray(initial_weights, dtype=np.float64).copy()
    if weights.ndim == 0 or weights.size == 0:
        raise ValueError("initial_weights must be a non-empty array.")
    if not np.all(np.isfinite(weights)):
        raise ValueError("initial_weights must contain only finite values.")
    if not callable(gradient_fn):
        raise ValueError("gradient_fn must be callable.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and greater than zero.")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps must be a non-negative integer.")

    history: list[ArrayF64] = []
    for _ in range(steps):
        gradients = np.asarray(gradient_fn(weights), dtype=np.float64)
        if gradients.shape != weights.shape:
            raise ValueError("gradient_fn must return an array with the weights' shape.")
        if not np.all(np.isfinite(gradients)):
            raise ValueError("gradient_fn must return only finite values.")
        weights = weights - learning_rate * gradients
        history.append(weights.copy())

    return weights, history
