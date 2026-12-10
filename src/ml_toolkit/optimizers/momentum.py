"""Gradient descent with an exponentially accumulated velocity.

The recurrence is ``velocity = momentum*velocity + gradient``.
Public exports: :func:`momentum_optimizer`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ArrayF64: TypeAlias = NDArray[np.float64]
GradientFunction: TypeAlias = Callable[[ArrayF64], ArrayLike]


def momentum_optimizer(
    gradient_fn: GradientFunction,
    initial_weights: ArrayLike,
    learning_rate: float = 0.1,
    momentum: float = 0.9,
    steps: int = 100,
) -> tuple[ArrayF64, list[ArrayF64]]:
    """Minimize an objective with a momentum velocity.

    Parameters
    ----------
    gradient_fn : callable
        Maps current weights to the gradient.
    initial_weights : array_like
        Starting parameter values; the input is not modified.
    learning_rate : float, default=0.1
        Positive step size.
    momentum : float, default=0.9
        Velocity decay in ``[0, 1)``.
    steps : int, default=100
        Non-negative number of updates.

    Returns
    -------
    tuple
        Final weights and a copy of the weights after every update.

    Raises
    ------
    ValueError
        If an input, gradient, or hyperparameter is invalid.

    Math
    ----
    ``v[t] = momentum*v[t-1] + g[t]`` and
    ``theta[t+1] = theta[t] - learning_rate*v[t]``.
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
    if not np.isfinite(momentum) or not 0 <= momentum < 1:
        raise ValueError("momentum must be in the interval [0, 1).")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps must be a non-negative integer.")

    velocity = np.zeros_like(weights)
    history: list[ArrayF64] = []
    for _ in range(steps):
        gradients = np.asarray(gradient_fn(weights), dtype=np.float64)
        if gradients.shape != weights.shape:
            raise ValueError("gradient_fn must return an array with the weights' shape.")
        if not np.all(np.isfinite(gradients)):
            raise ValueError("gradient_fn must return only finite values.")
        velocity = momentum * velocity + gradients
        weights = weights - learning_rate * velocity
        history.append(weights.copy())

    return weights, history
