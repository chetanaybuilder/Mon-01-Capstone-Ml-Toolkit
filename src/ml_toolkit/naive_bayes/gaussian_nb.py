"""Gaussian Naive Bayes."""

import numpy as np


def fit_gaussian_nb(X, y):

    classes = np.unique(y)

    means = []
    variances = []
    priors = []

    # Estimate each class's feature statistics and its frequency in the data.
    for cls in classes:

        data = X[y == cls]

        means.append(np.mean(data, axis=0))
        # The small offset prevents division by zero for constant features.
        variances.append(np.var(data, axis=0) + 1e-9)
        priors.append(len(data) / len(X))

    return classes, np.array(means), np.array(variances), np.array(priors)


def predict_gaussian_nb(X, model):

    classes, means, variances, priors = model

    predictions = []

    for sample in X:

        probabilities = []

        for i in range(len(classes)):

            difference = sample - means[i]

            log_likelihood = -0.5 * np.sum(
                np.log(2 * np.pi * variances[i])
                + difference ** 2 / variances[i]
            )
            probabilities.append(log_likelihood + np.log(priors[i]))

        predictions.append(classes[np.argmax(probabilities)])

    return np.array(predictions)