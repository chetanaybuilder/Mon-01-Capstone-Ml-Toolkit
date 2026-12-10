"""Single-step Adam updates with bias-corrected exponential gradient moments.

The update is ``theta -= lr * m_hat / (sqrt(v_hat) + epsilon)``.
Public exports: :func:`adam`.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ArrayF64: TypeAlias = NDArray[np.float64]
EPS: float = 1e-8


def adam(
    parameters: ArrayLike,
    gradients: ArrayLike,
    m: ArrayLike,
    v: ArrayLike,
    t: int,
    learning_rate: float = 0.001,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = EPS,
) -> tuple[ArrayF64, ArrayF64, ArrayF64]:
    """Apply one Adam parameter update and return its moment state.

    Parameters
    ----------
    parameters : array_like
        Current parameter values.
    gradients : array_like
        Gradient evaluated at ``parameters``.
    m, v : array_like
        Previous first- and second-moment estimates.
    t : int
        One-based update number used for bias correction.
    learning_rate : float, default=0.001
        Positive step size.
    beta1, beta2 : float, default=0.9, 0.999
        Exponential decay rates in ``[0, 1)``.
    epsilon : float, default=1e-8
        Positive stabilizer added to the denominator.

    Returns
    -------
    tuple of ndarray
        Updated parameters, first moment, and second moment.

    Raises
    ------
    ValueError
        If shapes, values, update number, or hyperparameters are invalid.

    Math
    ----
    ``m_t = beta1*m + (1-beta1)*g`` and
    ``v_t = beta2*v + (1-beta2)*g**2``. Bias correction compensates for
    moments initialized at zero during the early updates.
    """
    parameter_array = np.asarray(parameters, dtype=np.float64)
    gradient_array = np.asarray(gradients, dtype=np.float64)
    first_moment = np.asarray(m, dtype=np.float64)
    second_moment = np.asarray(v, dtype=np.float64)

    if parameter_array.ndim == 0 or parameter_array.size == 0:
        raise ValueError("parameters must be a non-empty array.")
    if not (
        parameter_array.shape
        == gradient_array.shape
        == first_moment.shape
        == second_moment.shape
    ):
        raise ValueError("parameters, gradients, m, and v must have identical shapes.")
    if not all(
        np.all(np.isfinite(array))
        for array in (parameter_array, gradient_array, first_moment, second_moment)
    ):
        raise ValueError("parameters, gradients, m, and v must contain only finite values.")
    if np.any(second_moment < 0):
        raise ValueError("v must contain non-negative second-moment values.")
    if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or t < 1:
        raise ValueError("t must be a positive integer.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and greater than zero.")
    if not np.isfinite(beta1) or not 0 <= beta1 < 1:
        raise ValueError("beta1 must be in the interval [0, 1).")
    if not np.isfinite(beta2) or not 0 <= beta2 < 1:
        raise ValueError("beta2 must be in the interval [0, 1).")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and greater than zero.")

    # Keep each moment as new state so the caller can explicitly carry it forward.
    first_moment = beta1 * first_moment + (1 - beta1) * gradient_array
    second_moment = beta2 * second_moment + (1 - beta2) * gradient_array**2

    # Correct zero-initialization bias before adapting the coordinate-wise step.
    corrected_first = first_moment / (1 - beta1**t)
    corrected_second = second_moment / (1 - beta2**t)
    updated = parameter_array - (
        learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
    )
    return updated, first_moment, second_moment
