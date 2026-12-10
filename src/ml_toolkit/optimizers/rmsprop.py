"""RMSProp optimizer."""

#importing numpy to perform RMSProp calculation
import numpy as np

#creating RMSprop optimizer function
def rmsprop(
        gradient_fn,
        intial_weigths,
        learning_rate = 0.1,
        beta = 0.9,
        epsilon = 1e-8,
        steps=100
):

 weights = np.array(intial_weigths,dtype=float)

 squared_gradients = np.zeros_like(weights)

 history = []

 for step in range(steps):
        gradients = np.asarray(gradient_fn(weights),dtype=float)
        squared_gradients = beta * squared_gradients + (1 - beta) * gradients**2
        weights = weights - learning_rate * gradients / (np.sqrt(squared_gradients) + epsilon)
        history.append(weights.copy())

 return weights, history