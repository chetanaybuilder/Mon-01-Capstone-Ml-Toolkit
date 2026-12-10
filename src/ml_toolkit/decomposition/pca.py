"""PCA"""



#importing numpy to perform PCA calculation
import numpy as np


def fit_pca(X, n_components):

    # Calculate feature means
    mean = np.mean(X, axis=0)

    # Center the dataset
    X_centered = X - mean

    # Calculate covariance matrix
    covariance_matrix = np.cov(X_centered, rowvar=False)

    # Calculate eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

    #Sort in descending order
    sorted_indices = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]

    # Select top principal components
    components = eigenvectors[:, :n_components]

    #Calculate explained variance
    explained_variance = eigenvalues[:n_components]

    explained_variance_ratio = (
        explained_variance / np.sum(eigenvalues)
    )

    return mean, components, explained_variance, explained_variance_ratio


def transform_pca(X, mean, components):

    # Center new dataset using training mean
    X_centered = X - mean

    # Project data onto principal components
    X_reduced = np.dot(X_centered, components)

    return X_reduced


def fit_transform_pca(X, n_components):

    mean, components, explained_variance, explained_variance_ratio = (
        fit_pca(X, n_components)
    )

    X_reduced = transform_pca(X, mean, components)

    return (
        X_reduced,
        mean,
        components,
        explained_variance,
        explained_variance_ratio
    )