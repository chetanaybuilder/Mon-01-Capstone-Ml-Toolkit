"""Gradient descent optimizer."""

import numpy as np


def gradient_descent(gradient_fn, initial_weights, learning_rate=0.1, steps=100):
    weights = np.array(initial_weights, dtype=float)
    history = []

    for step in range(steps):
        gradients = np.asarray(gradient_fn(weights), dtype=float)
        weights = weights - learning_rate * gradients
        history.append(weights.copy())

    return weights, history
