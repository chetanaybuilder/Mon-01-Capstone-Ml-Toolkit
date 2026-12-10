"""NumPy-first machine-learning algorithms and numerical utilities.

The package exposes optimizer updates, covariance-eigendecomposition PCA,
Gaussian Naive Bayes, and finite-difference gradient checking.
Public exports are listed in ``__all__``.
"""

from .decomposition.pca import fit_pca, fit_transform_pca, transform_pca
from .naive_bayes.gaussian_nb import fit_gaussian_nb, predict_gaussian_nb
from .optimizers.adam import adam
from .optimizers.gradient_descent import gradient_descent
from .optimizers.momentum import momentum_optimizer
from .optimizers.rmsprop import rmsprop
from .utils.gradient_checker import check_gradient, numerical_gradient

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "adam",
    "check_gradient",
    "fit_gaussian_nb",
    "fit_pca",
    "fit_transform_pca",
    "gradient_descent",
    "momentum_optimizer",
    "numerical_gradient",
    "predict_gaussian_nb",
    "rmsprop",
    "transform_pca",
]
