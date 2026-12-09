"""Momentum optimizer."""

import numpy as np


def momentum_optimizer(
    gradient_fn,
    initial_weights,
    learning_rate=0.1,
    momentum=0.9,
    steps=100,
):
    weights = np.array(initial_weights, dtype=float)
    velocity = np.zeros_like(weights)
    history = []

    for step in range(steps):
        gradients = np.asarray(gradient_fn(weights), dtype=float)
        velocity = momentum * velocity + gradients
        weights = weights - learning_rate * velocity
        history.append(weights.copy())

    return weights, history

