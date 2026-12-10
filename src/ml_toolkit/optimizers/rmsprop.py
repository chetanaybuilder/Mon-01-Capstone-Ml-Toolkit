"""RMSProp optimization with an exponentially averaged squared gradient.

The recurrence is ``s = beta*s + (1-beta)*gradient**2``.
Public exports: :func:`rmsprop`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ArrayF64: TypeAlias = NDArray[np.float64]
GradientFunction: TypeAlias = Callable[[ArrayF64], ArrayLike]
EPS: float = 1e-8


def rmsprop(
    gradient_fn: GradientFunction,
    intial_weigths: ArrayLike,
    learning_rate: float = 0.1,
    beta: float = 0.9,
    epsilon: float = EPS,
    steps: int = 100,
) -> tuple[ArrayF64, list[ArrayF64]]:
    """Minimize an objective with coordinate-wise RMSProp scaling.

    Parameters
    ----------
    gradient_fn : callable
        Maps current weights to the gradient.
    intial_weigths : array_like
        Starting parameter values. The spelling is retained for API
        compatibility; the input is not modified.
    learning_rate : float, default=0.1
        Positive step size.
    beta : float, default=0.9
        Squared-gradient decay in ``[0, 1)``.
    epsilon : float, default=1e-8
        Positive denominator stabilizer.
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
    ``s[t] = beta*s[t-1] + (1-beta)*g[t]**2`` and
    ``theta[t+1] = theta[t] - lr*g[t]/(sqrt(s[t])+epsilon)``.
    """
    weights = np.asarray(intial_weigths, dtype=np.float64).copy()
    if weights.ndim == 0 or weights.size == 0:
        raise ValueError("intial_weigths must be a non-empty array.")
    if not np.all(np.isfinite(weights)):
        raise ValueError("intial_weigths must contain only finite values.")
    if not callable(gradient_fn):
        raise ValueError("gradient_fn must be callable.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and greater than zero.")
    if not np.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError("beta must be in the interval [0, 1).")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and greater than zero.")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps must be a non-negative integer.")

    squared_gradients = np.zeros_like(weights)
    history: list[ArrayF64] = []
    for _ in range(steps):
        gradients = np.asarray(gradient_fn(weights), dtype=np.float64)
        if gradients.shape != weights.shape:
            raise ValueError("gradient_fn must return an array with the weights' shape.")
        if not np.all(np.isfinite(gradients)):
            raise ValueError("gradient_fn must return only finite values.")
        squared_gradients = beta * squared_gradients + (1 - beta) * gradients**2
        weights = weights - learning_rate * gradients / (
            np.sqrt(squared_gradients) + epsilon
        )
        history.append(weights.copy())

    return weights, history
