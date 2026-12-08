"""Gradient descent optimizer."""

#import numpy for calculating gardient descent
import numpy as np

#creating a function to perform gardient descent optimization
def gradient_descent(Learning_rate, gradient_fn, intial_weigths, learning_rate=0.1,steps=100):

    weights = np.array(intial_weigths,dtype=float)
    history = []

    for step in range(steps):
        gradients = np.asarray(gradient_fn(weights),dtype=float)

        weights = weights - learning_rate * gradients

        history.append(weights.copy())

        return weights , history
    
