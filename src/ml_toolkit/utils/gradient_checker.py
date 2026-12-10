"""Numerical gradient checking utilities."""


import numpy as np


def numerical_gradient(loss_function, parameters, epsilon=1e-5):

    gradients = np.zeros_like(parameters, dtype=float)

    # Perturb one parameter at a time and use a symmetric difference.
    for i in range(len(parameters)):

        original = parameters[i]

        parameters[i] = original + epsilon
        loss_plus = loss_function(parameters)

        parameters[i] = original - epsilon
        loss_minus = loss_function(parameters)

        gradients[i] = (loss_plus - loss_minus) / (2 * epsilon)

        # Leave the caller's parameter array unchanged.
        parameters[i] = original

    return gradients


def check_gradient(loss_function, parameters, analytical_gradient):

    numerical = numerical_gradient(loss_function, parameters)

    # A smaller norm means the analytical and numerical gradients agree more closely.
    difference = np.linalg.norm(analytical_gradient - numerical)

    return difference
