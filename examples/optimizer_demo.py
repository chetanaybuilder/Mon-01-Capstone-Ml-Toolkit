"""Compare optimizer updates on a one-dimensional quadratic objective."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from ml_toolkit import adam, gradient_descent, momentum_optimizer, rmsprop

ArrayF64: TypeAlias = NDArray[np.float64]


def quadratic_gradient(weights: ArrayF64) -> ArrayF64:
    """Return the gradient of the scalar quadratic objective."""
    return 2 * weights


def main() -> None:
    """Run each optimizer on the gradient of ``f(w) = w**2``."""
    initial = np.array([2.0])

    for name, result in (
        (
            "Gradient descent",
            gradient_descent(quadratic_gradient, initial, steps=25),
        ),
        ("Momentum", momentum_optimizer(quadratic_gradient, initial, steps=25)),
        ("RMSProp", rmsprop(quadratic_gradient, initial, steps=25)),
    ):
        weights, history = result
        print(f"{name}: weights={weights}, updates={len(history)}")

    parameters = np.array([2.0])
    first_moment = np.zeros_like(parameters)
    second_moment = np.zeros_like(parameters)
    updated, _, _ = adam(
        parameters,
        quadratic_gradient(parameters),
        first_moment,
        second_moment,
        t=1,
    )
    print(f"Adam: weights={updated}, updates=1")


if __name__ == "__main__":
    main()
