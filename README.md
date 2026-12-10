<div align="center">

<img src="./assets/hero-3d.svg" alt="ML-Toolkit: an ultra-3D first-principles machine-learning toolkit banner" width="100%" />

### Month 1 Capstone · Python & Math From Scratch

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2563EB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-vectorized-4F46E5?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/tests-13%20passing-059669?style=for-the-badge&logo=pytest&logoColor=white)](#verification-and-testing)
[![Capstone](https://img.shields.io/badge/Month%201-Capstone-F97316?style=for-the-badge)](#8-month-engineering-roadmap)
[![No ML frameworks](https://img.shields.io/badge/ML%20frameworks-none-0F172A?style=for-the-badge)](#philosophy)

**A small, transparent ML engine built from NumPy, linear algebra, and tested numerical fundamentals.**

[Architecture](#architecture) · [Mathematics](#mathematical-foundations) · [Modules & API](#modules-and-api) · [Verification](#verification-and-testing) · [Installation](#quickstart-and-installation) · [Roadmap](#8-month-engineering-roadmap)

</div>

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Philosophy

`ml-toolkit` is a compact learning project for implementing core machine-learning primitives directly, rather than hiding their mechanics behind a high-level ML framework. NumPy supplies array operations; the repository supplies the update rules, covariance eigendecomposition, Gaussian likelihoods, and finite-difference checks.

The point is not to replace production frameworks. It is to make the math and state transitions inspectable, and to verify the implementations with focused tests.

| Optimizers | PCA | Gaussian Naive Bayes | Gradient checking |
|---|---|---|---|
| Gradient descent, momentum, RMSProp, and Adam updates | Center, form covariance, rank eigenvectors, and project | Estimate per-class Gaussian statistics and compare log posteriors | Compare an analytical gradient with a centered finite difference |

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Architecture

<div align="center">
<img src="./assets/architecture-3d.svg" alt="Exploded isometric view of the ml-toolkit package layers" width="100%" />
</div>

The layers represent the package's learning flow. The repository currently depends on NumPy; `pytest` is an optional test dependency. There is no separate calculus engine or framework abstraction: the gradient checker and algorithms are small, directly callable functions.

### Repository layout

```text
ml-toolkit/
├── .gitignore
├── README.md
├── examples/
│   ├── classification_demo.py
│   ├── optimizer_demo.py
│   └── pca_demo.py
├── src/
│   └── ml_toolkit/
│       ├── __init__.py
│       ├── decomposition/
│       │   ├── __init__.py
│       │   └── pca.py
│       ├── naive_bayes/
│       │   ├── __init__.py
│       │   └── gaussian_nb.py
│       ├── optimizers/
│       │   ├── __init__.py
│       │   ├── adam.py
│       │   ├── gradient_descent.py
│       │   ├── momentum.py
│       │   └── rmsprop.py
│       └── utils/
│           ├── __init__.py
│           └── gradient_checker.py
├── assets/
│   ├── architecture-3d.svg
│   ├── divider-3d.svg
│   ├── hero-3d.svg
│   └── optimizers-3d.svg
├── tests/
│   ├── test_gradient_checker.py
│   ├── test_naive_bayes.py
│   ├── test_optimizers.py
│   └── test_pca.py
├── pyproject.toml
└── requirements.txt
```

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Mathematical foundations

All API names below are the functions implemented in this repository. The public package namespace re-exports these functions from `ml_toolkit`; their parameter lists remain those of the corresponding implementation modules.

### Optimizers

An optimizer repeatedly evaluates a gradient and changes the current parameter vector. The implementations here expose their update history for gradient descent, momentum, and RMSProp; Adam exposes its moment state so callers can carry it between steps.

<img src="./assets/optimizers-3d.svg" alt="Isometric contour bowl comparing illustrative SGD, Momentum, and Adam optimization trajectories" width="100%" />

For plain gradient descent, momentum, and RMSProp, respectively:

$$
\theta_{t+1} = \theta_t - \eta g_t,\qquad
v_t = \mu v_{t-1} + g_t,\quad \theta_{t+1} = \theta_t - \eta v_t
$$

$$
s_t = \beta s_{t-1} + (1-\beta)g_t^2,\qquad
\theta_{t+1} = \theta_t - \eta\frac{g_t}{\sqrt{s_t}+\epsilon}
$$

Adam combines first- and second-moment estimates and corrects their initial bias:

$$
m_t = \beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t = \beta_2v_{t-1}+(1-\beta_2)g_t^2
$$
$$
\hat m_t = \frac{m_t}{1-\beta_1^t},\quad
\hat v_t = \frac{v_t}{1-\beta_2^t},\quad
\theta_{t+1} = \theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

```python
import numpy as np
from ml_toolkit import adam, gradient_descent, momentum_optimizer, rmsprop

gradient = lambda weights: 2 * weights
initial = np.array([2.0])

weights, history = gradient_descent(
    gradient, initial, learning_rate=0.1, steps=25
)
momentum_weights, momentum_history = momentum_optimizer(
    gradient, initial, learning_rate=0.1, momentum=0.9, steps=25
)
rms_weights, rms_history = rmsprop(
    gradient, initial, learning_rate=0.1, steps=10
)

# Adam is a single update; carry parameters and moment arrays across calls.
parameters = np.array([1.0])
first_moment = np.zeros_like(parameters)
second_moment = np.zeros_like(parameters)
parameters, first_moment, second_moment = adam(
    parameters, np.array([2.0]), first_moment, second_moment, t=1
)
```

<details>
<summary>View Mathematical Derivation &amp; Internals</summary>

`gradient_descent(gradient_fn, initial_weights, learning_rate=0.1, steps=100)` converts the initial weights to a floating-point NumPy array, applies the gradient update for each step, and appends a copy of every updated vector to `history`. `momentum_optimizer(gradient_fn, initial_weights, learning_rate=0.1, momentum=0.9, steps=100)` starts velocity at zero and accumulates the current gradient with the previous velocity.

`rmsprop(gradient_fn, intial_weigths, learning_rate=0.1, beta=0.9, epsilon=1e-8, steps=100)` tracks an exponentially weighted average of squared gradients. The spelling `intial_weigths` is the actual parameter name in the current function signature.

`adam(parameters, gradients, m, v, t, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8)` performs one update and returns `(parameters, m, v)`. Increment `t` on subsequent calls and pass the returned state back in. In all four implementations, gradients are supplied as NumPy-compatible arrays; there are no optimizer classes.

</details>

### PCA with covariance eigendecomposition

PCA finds orthogonal directions that explain the largest variance in centered data. This implementation computes a feature covariance matrix, sorts its eigenpairs from greatest to least eigenvalue, and projects centered observations onto the selected eigenvectors. It does **not** implement an SVD code path.

$$
X_c = X-\mu,\qquad C = \operatorname{cov}(X_c),\qquad
C v_i = \lambda_i v_i
$$
$$
Z = X_c V_k,\qquad
r_i = \frac{\lambda_i}{\sum_j \lambda_j}
$$

```python
import numpy as np
from ml_toolkit import fit_pca, fit_transform_pca, transform_pca

X = np.array([
    [-2.0, -1.0],
    [-1.0, -2.0],
    [ 1.0,  2.0],
    [ 2.0,  1.0],
])

Z, mean, components, variance, variance_ratio = fit_transform_pca(
    X, n_components=1
)
new_projection = transform_pca(X, mean, components)
# Or fit separately: mean, components, variance, ratio = fit_pca(X, 1)
```

<details>
<summary>View Mathematical Derivation &amp; Internals</summary>

`fit_pca(X, n_components)` returns `(mean, components, explained_variance, explained_variance_ratio)`. It centers along axis 0, calls `np.cov(X_centered, rowvar=False)`, uses the symmetric eigensolver `np.linalg.eigh`, sorts eigenvalues descending, then keeps the requested leading eigenvectors. The explained-variance ratio is the selected eigenvalue divided by the sum of all eigenvalues.

`transform_pca(X, mean, components)` centers new data with the supplied training mean and returns `np.dot(X_centered, components)`. `fit_transform_pca(X, n_components)` returns `(X_reduced, mean, components, explained_variance, explained_variance_ratio)`. The code uses NumPy's covariance/eigenvalue implementation; it does not calculate an SVD or expose an SVD API.

</details>

### Gaussian Naive Bayes

Gaussian Naive Bayes estimates a mean and variance for each feature within each observed class, then combines independent-feature Gaussian log-likelihoods with the class log prior. Log space avoids multiplying many small probabilities. The implementation uses a small variance offset (`1e-9`) for numerical stability; it does not apply categorical Laplace smoothing.

$$
\log P(y=c\mid x) \propto \log P(y=c)
-\frac{1}{2}\sum_j\left[
\log(2\pi\sigma^2_{cj})+
\frac{(x_j-\mu_{cj})^2}{\sigma^2_{cj}}
\right]
$$

```python
import numpy as np
from ml_toolkit import fit_gaussian_nb, predict_gaussian_nb

X = np.array([[0.0], [1.0], [4.0], [5.0]])
y = np.array([10, 10, 20, 20])
model = fit_gaussian_nb(X, y)
predictions = predict_gaussian_nb(np.array([[0.2], [4.8]]), model)
```

<details>
<summary>View Mathematical Derivation &amp; Internals</summary>

`fit_gaussian_nb(X, y)` obtains sorted unique labels with `np.unique`, and returns `(classes, means, variances, priors)`. For each class, it selects `X[y == cls]`, computes the feature-wise mean and population variance (`np.var`, default `ddof=0`) plus `1e-9`, and computes the class frequency divided by the number of samples.

`predict_gaussian_nb(X, model)` expects that four-element tuple. For every sample and class, it sums feature log-densities and adds the log prior; `np.argmax` selects the class with the greatest score. The result is a NumPy array of predicted class labels.

</details>

### Numerical gradient checking

A gradient checker provides a numerical reference for a gradient derived by hand. For each coordinate, this implementation perturbs the caller's parameter array in both directions, computes a symmetric finite difference, and restores the original value.

$$
\frac{\partial f}{\partial x_i}
\approx \frac{f(x+\epsilon e_i)-f(x-\epsilon e_i)}{2\epsilon}
$$

```python
import numpy as np
from ml_toolkit import check_gradient, numerical_gradient

parameters = np.array([1.5, -2.0, 0.25])
loss = lambda values: np.sum(values ** 2)
analytical = 2 * parameters

numerical = numerical_gradient(loss, parameters)
difference_norm = check_gradient(loss, parameters, analytical)
assert difference_norm < 1e-8
```

<details>
<summary>View Mathematical Derivation &amp; Internals</summary>

`numerical_gradient(loss_function, parameters, epsilon=1e-5)` allocates a floating-point output with the same shape as `parameters`, then perturbs each index by `+epsilon` and `-epsilon`. It restores each coordinate before moving to the next, so the input remains unchanged when `loss_function` does not mutate it.

`check_gradient(loss_function, parameters, analytical_gradient)` calls `numerical_gradient` with its default epsilon and returns the **absolute Euclidean norm** `np.linalg.norm(analytical_gradient - numerical)`. This is not a relative-error metric and the function itself does not enforce a tolerance; callers/tests choose the threshold.

</details>

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Modules and API

The package root (`import ml_toolkit`) re-exports the following names:

| Public function | Signature / result |
|---|---|
| `gradient_descent` | `(gradient_fn, initial_weights, learning_rate=0.1, steps=100)` → final weights, history |
| `momentum_optimizer` | `(gradient_fn, initial_weights, learning_rate=0.1, momentum=0.9, steps=100)` → final weights, history |
| `rmsprop` | `(gradient_fn, intial_weigths, learning_rate=0.1, beta=0.9, epsilon=1e-8, steps=100)` → final weights, history |
| `adam` | `(parameters, gradients, m, v, t, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8)` → updated parameters and moment states |
| `fit_pca` | `(X, n_components)` → mean, components, variance, variance ratio |
| `transform_pca` | `(X, mean, components)` → projected data |
| `fit_transform_pca` | `(X, n_components)` → projected data and fitted PCA values |
| `fit_gaussian_nb` | `(X, y)` → classes, means, variances, priors |
| `predict_gaussian_nb` | `(X, model)` → predicted labels |
| `numerical_gradient` | `(loss_function, parameters, epsilon=1e-5)` → numerical gradient |
| `check_gradient` | `(loss_function, parameters, analytical_gradient)` → absolute difference norm |

There are no classes named `SGD`, `Momentum`, `Adam`, or `PCA` in the current package. The corresponding operations are functions. `rmsprop` is also included in the optimizer module and public API.

## Verification and testing

Run the test suite from the repository root:

```powershell
python -m pytest
```

The current tests cover optimizer update/state behavior, PCA component ordering and projection shapes, Gaussian Naive Bayes statistics and predictions, and numerical-gradient correctness without input mutation. The repository's gradient-check test asserts an **absolute norm below `1e-8`** for a quadratic example (which is stricter than `1e-7`); this is not a general relative-error guarantee. The audited baseline completed with **13 passing tests**.

| Area | Verified behavior | Scope of current evidence |
|---|---|---|
| Optimizers | Updates reduce a simple quadratic objective; Adam's first-step moments and parameter update are checked | Unit tests; no cross-optimizer timing benchmark |
| PCA | Components are orthonormal and ordered by variance; projection dimensions and fitted return values are checked | Unit tests; no dataset compression benchmark |
| Gaussian Naive Bayes | Class statistics, priors, and predictions on separated examples are checked | Unit tests; no general accuracy claim |
| Gradient checker | Numerical derivative agrees with the quadratic analytical gradient; parameters remain unchanged | Unit tests; absolute norm check, not relative error |

No runtime, accuracy, or memory benchmark suite is present, so this README makes no measured performance claims.

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Quickstart and installation

The package requires Python 3.10 or later and NumPy. `pytest` is available through the `test` optional dependency.

```powershell
git clone https://github.com/chetanaybuilder/Mon-01-Capstone-Ml-Toolkit.git
cd Mon-01-Capstone-Ml-Toolkit
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest
```

On Windows PowerShell, if script activation is restricted by local policy, invoke the environment's interpreter directly as `.venv\Scripts\python.exe -m pip install -e ".[test]"` and `.venv\Scripts\python.exe -m pytest`.

The runtime dependency can alternatively be installed from the repository's `requirements.txt` (`numpy>=1.24`), but editable installation via `pyproject.toml` is the recommended development setup.

## 8-month engineering roadmap

**Month 1 is complete:** Python foundations, the data stack, and mathematical primitives applied in this capstone. The later stages below are a learning progression, not claims about features already implemented in this repository.

| Month | Focus | Status |
|---|---|---|
| 1 | Python Zero to Hero, Data Stack & Math | **COMPLETED** · This project |
| 2 | Classical ML & Autograd | Upcoming |
| 3 | Transformers & GPT-Style Language Models | Upcoming |
| 4 | Fine-Tuning, Evaluation & Alignment | Upcoming |
| 5 | RAG Systems & Agents | Upcoming |
| 6 | Multimodal Learning | Upcoming |
| 7 | Reinforcement Learning & Efficiency | Upcoming |
| 8 | Research Flagship Project | Upcoming |

<div align="center">

**Made for learning by building — one equation, implementation, and test at a time.**

</div>
