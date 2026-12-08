"""Momentum optimizer."""

#importing numpy for calculating momentum optimization
import numpy as np

#creating a function to perform momentum optimization
def momentum_optimizer(Learning_rate, gradient_fn, initial_weights, learning_rate=0.1, momentum=0.9,
 steps=100,beta=0.9):

    weights = np.array(initial_weights,dtype=float)
    velocity = np.zeros_like(weights)

    history = []

    for step in range(steps):
       gradients = np.asarray(gradient_fn(weights),dtype=float)

       velocity = beta * velocity + gradients

       weights = weights - Learning_rate * velocity

       history.append(weights.copy())

       return weights,history


