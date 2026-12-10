"""Fit and evaluate Gaussian Naive Bayes on a tiny labeled dataset."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from ml_toolkit import fit_gaussian_nb, predict_gaussian_nb

ArrayF64: TypeAlias = NDArray[np.float64]


def main() -> None:
    """Classify samples from two well-separated one-dimensional classes."""
    features: ArrayF64 = np.array([[0.0], [1.0], [4.0], [5.0]])
    labels: NDArray[np.int64] = np.array([10, 10, 20, 20])
    model = fit_gaussian_nb(features, labels)
    predictions = predict_gaussian_nb(np.array([[0.2], [4.8]]), model)
    print(f"Predicted labels: {predictions}")


if __name__ == "__main__":
    main()
