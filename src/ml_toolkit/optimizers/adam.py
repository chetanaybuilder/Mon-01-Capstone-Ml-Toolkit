"""Adam optimizer."""

#importing numpy to perform adam calculation
import numpy as np



# Creating the Adam optimizer function
def adam(
    parameters,
    gradients,
    m,
    v,
    t,
    learning_rate=0.001,
    beta1=0.9,
    beta2=0.999,
    epsilon=1e-8
):
    # First moment (Momentum)
    m = beta1 * m + (1 - beta1) * gradients

    # Second moment (RMSProp-like)
    v = beta2 * v + (1 - beta2) * (gradients ** 2)

    # Bias correction
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)

    # Update parameters
    parameters = parameters - (
        learning_rate * m_hat /
        (np.sqrt(v_hat) + epsilon)
    )

    return parameters, m, v