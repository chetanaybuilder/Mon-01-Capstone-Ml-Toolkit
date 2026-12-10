"""Fit PCA and print the reduced samples and explained variance."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from ml_toolkit import fit_transform_pca

ArrayF64: TypeAlias = NDArray[np.float64]


def main() -> None:
    """Project a small two-feature dataset onto its leading component."""
    features: ArrayF64 = np.array(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]]
    )
    reduced, _, _, variance, variance_ratio = fit_transform_pca(
        features, n_components=1
    )
    print("Projected samples:")
    print(reduced)
    print(f"Explained variance: {variance}")
    print(f"Explained variance ratio: {variance_ratio}")


if __name__ == "__main__":
    main()
