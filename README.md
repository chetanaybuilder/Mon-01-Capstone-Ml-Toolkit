<div align="center">

<img src="./assets/hero-3d.svg" alt="Animated isometric ML-Toolkit banner with a glowing loss landscape and orbiting data particles" width="100%" />

### Month 1 Capstone · Python Zero to Hero, Data Stack &amp; Math

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2563EB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy only](https://img.shields.io/badge/runtime-NumPy%20only-4F46E5?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/pytest-13%20passing-059669?style=for-the-badge&logo=pytest&logoColor=white)](#verification)
[![Capstone](https://img.shields.io/badge/Month%201-Capstone-F97316?style=for-the-badge)](#8-month-ai-ml-engineering-roadmap)
[![No ML frameworks](https://img.shields.io/badge/ML%20frameworks-none-0F172A?style=for-the-badge)](#first-principles-philosophy)

**A compact, inspectable machine-learning toolkit built from NumPy and tested mathematical primitives.**

[Philosophy](#first-principles-philosophy) · [Architecture](#architecture) · [Algorithms](#mathematical-deep-dives) · [API](#complete-public-api) · [Benchmarks](#measured-benchmarks) · [Verification](#verification) · [Quickstart](#quickstart) · [Roadmap](#8-month-ai-ml-engineering-roadmap)

</div>

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## First-principles philosophy

This capstone implements familiar machine-learning building blocks directly, so their state, equations, and numerical behavior can be inspected rather than hidden behind a high-level framework. NumPy provides array storage and linear algebra; the repository implements the update rules, covariance eigendecomposition, class-conditional Gaussian statistics, projections, and finite-difference checks.

The goal is not to replace production ML systems. It is to understand exactly what the code computes and to validate the math with focused tests. The package uses functions (not estimator or optimizer classes) and has NumPy as its only runtime dependency.

| Module | Real capabilities | Key implementation detail |
|---|---|---|
| `optimizers` | Gradient descent, momentum, RMSProp, and single-step Adam | Explicit NumPy updates; iterative methods return copied weight history |
| `decomposition.pca` | PCA fit, transform, and fit-transform | Centered covariance matrix and symmetric eigendecomposition with `np.linalg.eigh` |
| `naive_bayes.gaussian_nb` | Gaussian Naive Bayes fit and prediction | Per-class feature moments and summed log-likelihood plus log prior |
| `utils.gradient_checker` | Centered numerical gradient and comparison norm | Coordinate-wise symmetric finite differences; restores the input after normal evaluation |

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Architecture

<div align="center">
<img src="./assets/architecture-3d.svg" alt="Four-layer exploded view of the NumPy core, numerical gradient validation, algorithms, and public package API" width="100%" />
</div>

The illustration is a conceptual view of the actual package. There is no separate backend, calculus subsystem, SVD implementation, or model-class hierarchy: the numerical checker and algorithms are small functions over NumPy arrays. A small optional microbenchmark runner is included below.

### Repository map

```text
ml-toolkit/
├── .gitignore
├── README.md
├── assets/
│   ├── architecture-3d.svg
│   ├── benchmark-results.svg
│   ├── divider-3d.svg
│   ├── hero-3d.svg
│   ├── manifolds-3d.svg
│   ├── naive-bayes-3d.svg
│   └── optimizers-3d.svg
├── benchmarks/
│   └── run_benchmarks.py
├── examples/
│   ├── classification_demo.py
│   ├── optimizer_demo.py
│   └── pca_demo.py
├── pyproject.toml
├── requirements.txt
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
└── tests/
    ├── test_gradient_checker.py
    ├── test_naive_bayes.py
    ├── test_optimizers.py
    └── test_pca.py
```

The `src/` layout is idiomatic for a small distributable Python library. The package root re-exports the public functions; subpackage `__init__.py` files are descriptive modules. `pyproject.toml` requires Python 3.10+, depends on NumPy, and offers `pytest` through the `test` extra.

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Mathematical deep dives

All names and signatures here are grounded in the package source. No model or optimizer classes are provided.

### Optimizers

Each optimizer consumes an array of current weights and a gradient function (except `adam`, which takes a precomputed gradient and state). The iterative methods run a fixed number of updates and retain a copy after each update, allowing callers to inspect convergence without the optimizer mutating their starting array.

<img src="./assets/optimizers-3d.svg" alt="Illustrative contour bowl comparing gradient descent, momentum, and Adam trajectories; not benchmark data" width="100%" />

**Gradient descent** applies a fixed step:

$$
\theta_{t+1} = \theta_t - \eta g_t
$$

**Momentum** accumulates an exponentially weighted velocity:

$$
u_t = \mu u_{t-1} + g_t,\qquad
\theta_{t+1} = \theta_t - \eta u_t
$$

**RMSProp** scales each coordinate by an exponentially averaged squared gradient:

$$
s_t = \beta s_{t-1} + (1-\beta)g_t^2,\qquad
\theta_{t+1} = \theta_t - \eta\frac{g_t}{\sqrt{s_t}+\epsilon}
$$

**Adam** combines first and second moments, then corrects their zero-initialization bias:

$$
m_t = \beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t = \beta_2v_{t-1}+(1-\beta_2)g_t^2
$$
$$
\hat m_t = \frac{m_t}{1-\beta_1^t},\qquad
\hat v_t = \frac{v_t}{1-\beta_2^t},\qquad
\theta_{t+1} = \theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

```python
import numpy as np
from ml_toolkit import adam, gradient_descent, momentum_optimizer, rmsprop

def quadratic_gradient(weights: np.ndarray) -> np.ndarray:
    return 2 * weights

initial = np.array([2.0])
weights, history = gradient_descent(
    quadratic_gradient, initial, learning_rate=0.1, steps=25
)
momentum_weights, momentum_history = momentum_optimizer(
    quadratic_gradient, initial, learning_rate=0.1, momentum=0.9, steps=25
)
rms_weights, rms_history = rmsprop(
    quadratic_gradient, initial, learning_rate=0.1, steps=10
)

# Adam performs one update; pass returned state into the next call.
parameters = np.array([1.0])
m = np.zeros_like(parameters)
v = np.zeros_like(parameters)
parameters, m, v = adam(
    parameters, np.array([2.0]), m, v, t=1, learning_rate=0.1
)
```

<details>
<summary>View Step-by-Step Derivation &amp; Internals</summary>

- `gradient_descent(gradient_fn, initial_weights, learning_rate=0.1, steps=100)` converts weights to `float64`, evaluates the gradient at the current weights, subtracts `learning_rate * gradient`, and appends a copy to history.
- `momentum_optimizer(gradient_fn, initial_weights, learning_rate=0.1, momentum=0.9, steps=100)` starts velocity at zero, accumulates `momentum * velocity + gradient`, then applies the velocity-scaled update.
- `rmsprop(gradient_fn, intial_weigths, learning_rate=0.1, beta=0.9, epsilon=1e-8, steps=100)` tracks squared gradients and divides each step by their square-root average plus epsilon. The misspelled argument `intial_weigths` is intentionally retained to preserve the existing public keyword signature.
- `adam(parameters, gradients, m, v, t, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8)` performs one update and returns `(updated_parameters, updated_m, updated_v)`. Callers advance `t` and pass the returned state for later updates.
- Inputs should be numeric arrays with shapes appropriate for the operation. The original implementation does not provide a shared input-validation layer.

The artwork's trajectories are explanatory. No optimizer timing, iteration-to-target, or cross-method speed comparison is measured by this project.

</details>

<img src="./assets/divider-3d.svg" alt="" width="100%" />

### PCA: covariance eigendecomposition and projection

PCA centers samples, computes the feature covariance, and retains eigenvectors corresponding to the largest eigenvalues. The selected directions are orthogonal; projection maps the centered samples into the chosen lower-dimensional coordinate system.

<img src="./assets/manifolds-3d.svg" alt="PCA eigenvector subspace beside a centered finite-difference gradient-check manifold" width="100%" />

$$
X_c = X-\mu,\qquad C=\operatorname{cov}(X_c),\qquad C v_i = \lambda_i v_i
$$
$$
Z = X_c V_k,\qquad
\mathrm{ratio}_i = \frac{\lambda_i}{\sum_j \lambda_j}
$$

This repository uses a covariance matrix and `np.linalg.eigh`. Although the hero pills call out PCA, **there is no SVD-based implementation or SVD function**.

```python
import numpy as np
from ml_toolkit import fit_pca, fit_transform_pca, transform_pca

X = np.array([
    [-2.0, -1.0],
    [-1.0, -2.0],
    [ 1.0,  2.0],
    [ 2.0,  1.0],
])

Z, mean, components, variance, ratio = fit_transform_pca(X, n_components=1)
new_projection = transform_pca(X, mean, components)
mean, components, variance, ratio = fit_pca(X, n_components=1)
```

<details>
<summary>View Step-by-Step Derivation &amp; Internals</summary>

- `fit_pca(X, n_components)` expects a two-dimensional matrix with at least two samples and a valid component count.
- It computes the feature mean and centers `X`; centering makes covariance measure variation around the observed mean.
- `np.cov(centered, rowvar=False)` forms feature covariance. With one feature, NumPy returns a scalar covariance and the current implementation does not convert it to a 2D matrix.
- The symmetric eigensolver `np.linalg.eigh` yields eigenvalues and eigenvectors. Sorting eigenvalues descending aligns the leading components with greatest variance.
- `fit_pca` returns `(mean, components, explained_variance, explained_variance_ratio)`.
- `transform_pca(X, mean, components)` checks feature dimensions and returns `(X - mean) @ components`.
- `fit_transform_pca(X, n_components)` composes fit and transform and returns `(projected, mean, components, explained_variance, explained_variance_ratio)`.
- When every feature is constant, total variance is zero and the explained-variance ratio division is undefined.

</details>

<img src="./assets/divider-3d.svg" alt="" width="100%" />

### Gaussian Naive Bayes

The classifier estimates a Gaussian distribution for each feature within each class, assuming conditional feature independence. Prediction chooses the class with the greatest log prior plus the sum of its feature log-likelihoods. A small variance floor avoids division by zero for constant features.

<img src="./assets/naive-bayes-3d.svg" alt="Conceptual isometric view of class-conditional Gaussian distributions feeding log-likelihood scoring and class selection" width="100%" />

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
<summary>View Step-by-Step Derivation &amp; Internals</summary>

- `fit_gaussian_nb(X, y)` expects a 2D feature array and a label for each sample.
- `np.unique(y)` defines the class order. For each class, the implementation estimates feature means, population variances (`np.var`, default `ddof=0`) plus `VARIANCE_EPS = 1e-9`, and empirical class prior `class_count / sample_count`.
- The fitted model is the tuple `(classes, means, variances, priors)`.
- `predict_gaussian_nb(X, model)` expects the model tuple returned by `fit_gaussian_nb`, then calculates one log posterior per class and sample.
- Log likelihoods are summed rather than multiplying tiny densities, mitigating probability underflow; the predicted label is the class at `argmax`.

This is Gaussian Naive Bayes, not a categorical count model. It has no Laplace-smoothed categorical likelihood.

</details>

<img src="./assets/divider-3d.svg" alt="" width="100%" />

### Numerical gradient checker

The gradient checker estimates each partial derivative by evaluating the loss on both sides of one coordinate. The symmetric stencil cancels the leading first-order error term, giving second-order truncation error with respect to the step size.

<img src="./assets/manifolds-3d.svg" alt="Gradient-checking loss manifold with tangent plane and plus/minus epsilon secant probes" width="100%" />

$$
\frac{\partial f}{\partial x_i}
\approx \frac{f(x+\epsilon e_i)-f(x-\epsilon e_i)}{2\epsilon}
$$

```python
import numpy as np
from ml_toolkit import check_gradient, numerical_gradient

parameters = np.array([1.5, -2.0, 0.25])
def loss(values: np.ndarray) -> float:
    return float(np.sum(values**2))

analytical = 2 * parameters
numerical = numerical_gradient(loss, parameters, epsilon=1e-5)
error_norm = check_gradient(loss, parameters, analytical)
assert error_norm < 1e-8
```

<details>
<summary>View Step-by-Step Derivation &amp; Internals</summary>

- `numerical_gradient(loss_function, parameters, epsilon=1e-5)` perturbs each coordinate in the supplied array, evaluates the loss at `x_i + epsilon` and `x_i - epsilon`, computes the centered quotient, then restores that coordinate.
- `check_gradient(loss_function, parameters, analytical_gradient)` invokes the numerical checker with its default epsilon and returns `np.linalg.norm(analytical - numerical)`.
- The input is restored after normal evaluation; if the loss callback raises during a perturbation, the implementation does not use a `finally` block to restore it.
- The reported difference is an **absolute Euclidean norm**, not a normalized relative error. The caller chooses the acceptance threshold.

</details>

## Complete public API

The root namespace (`import ml_toolkit`) exports these functions and `__version__`. Each function can also be imported directly from its implementation module.

| Export | Signature | Return value |
|---|---|---|
| `gradient_descent` | `(gradient_fn, initial_weights, learning_rate=0.1, steps=100)` | `(final_weights, history)` |
| `momentum_optimizer` | `(gradient_fn, initial_weights, learning_rate=0.1, momentum=0.9, steps=100)` | `(final_weights, history)` |
| `rmsprop` | `(gradient_fn, intial_weigths, learning_rate=0.1, beta=0.9, epsilon=1e-8, steps=100)` | `(final_weights, history)` |
| `adam` | `(parameters, gradients, m, v, t, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8)` | `(updated_parameters, m, v)` |
| `fit_pca` | `(X, n_components)` | `(mean, components, explained_variance, explained_variance_ratio)` |
| `transform_pca` | `(X, mean, components)` | Projected samples |
| `fit_transform_pca` | `(X, n_components)` | `(projected, mean, components, explained_variance, explained_variance_ratio)` |
| `fit_gaussian_nb` | `(X, y)` | `(classes, means, variances, priors)` |
| `predict_gaussian_nb` | `(X, model)` | Predicted class labels |
| `numerical_gradient` | `(loss_function, parameters, epsilon=1e-5)` | Numerical gradient array |
| `check_gradient` | `(loss_function, parameters, analytical_gradient)` | Absolute L2 difference as `float` |

There are no classes named `SGD`, `Momentum`, `Adam`, `PCA`, or `GaussianNB`; these algorithms are functions. The package does not expose a standalone SVD, autograd engine, train/validation framework, or scoring API.

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Numerical stability and complexity

Let `n` be sample count, `d` feature/parameter count, `k` retained PCA components, `c` classes, `T` iterative optimizer steps, and `C_f` the cost of one loss evaluation. Complexity is for the implemented dense NumPy paths; optimizer history is included where returned.

| Operation | Time | Extra space | Numerical behavior in the source |
|---|---:|---:|---|
| Gradient descent | `O(Td)` | `O(Td)` history + `O(d)` weights | Fixed learning rate; no input validation |
| Momentum | `O(Td)` | `O(Td)` history + `O(d)` velocity | Velocity starts at zero |
| RMSProp | `O(Td)` | `O(Td)` history + `O(d)` squared-gradient state | Adds `epsilon=1e-8` to the denominator |
| Adam | `O(d)` per update | `O(d)` for parameters and two moments | Bias correction; adds `epsilon=1e-8` |
| PCA fit | `O(nd² + d³)` | `O(nd + d²)` | Centers data and sorts covariance eigenpairs; zero total variance is unguarded |
| PCA transform | `O(ndk)` | `O(nk)` output | Centers using the supplied mean |
| Gaussian NB fit | `O(nd)` | `O(cd)` statistics | Adds `1e-9` to each class-feature variance |
| Gaussian NB predict | `O(ncd)` | `O(n+c)` prediction and score workspace | Adds log-likelihoods and log priors |
| Numerical gradient | `O(d C_f)` | `O(d)` gradient | Centered differences with default `epsilon=1e-5`; restores input on normal return |
| Gradient comparison | `O(d C_f)` | `O(d)` | Returns the absolute L2 norm |

PCA complexity assumes a dense `d × d` covariance eigendecomposition. These are algorithmic estimates, not measured complexity fits.

## Measured benchmarks

The chart below is generated by [run_benchmarks.py](./benchmarks/run_benchmarks.py) from the functions in this repository.

<img src="./assets/benchmark-results.svg" alt="Isometric 3D chart of measured median runtimes for optimizer functions and core toolkit tasks" width="100%" />

Measurements on **Python 3.14.5, NumPy 2.5.0, Windows 11**; median of 7 samples, each averaging 3 calls after 2 warmup batches:

| Workload | Input / work | Median |
|---|---|---:|
| Gradient descent | 512 parameters × 300 updates | 5.66 ms |
| Momentum | 512 parameters × 300 updates | 6.68 ms |
| RMSProp | 512 parameters × 300 updates | 13.95 ms |
| Adam | 512 parameters × 300 single-step calls | 19.49 ms |
| PCA fit-transform | 1,000 × 16 samples, 4 components | 0.84 ms |
| Gaussian NB fit + predict | 1,000 × 8 samples, 3 classes | 89.77 ms |
| Gradient check | 64 parameters | 1.46 ms |

These are local microbenchmark observations, not expected or guaranteed runtimes. The optimizer timings include history allocation for the three iterative functions; Adam exposes one update at a time, so the runner loops over its public single-step function. Other task workloads differ and should not be compared as if they performed identical work. Re-run after installing the package to refresh the SVG and terminal results:

```powershell
python benchmarks\run_benchmarks.py
```

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Verification

Run the full suite with verbose output:

```powershell
python -m pytest -v
```

The **13 tests** cover package-level PCA exports/version, optimizer updates, PCA eigenvector ordering and projections, Gaussian class statistics/predictions, and centered finite differences. The gradient test checks an absolute norm **below `1e-8`** for a quadratic example; this is not a general relative-error guarantee.

The iterative optimizers copy their starting weights and record a copy after each update. Adam is a single-step function whose moment arrays are supplied and returned by the caller. The gradient checker temporarily changes the supplied parameter array and restores it after successful evaluations.

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## Quickstart

From the repository root, create a Python 3.10+ environment, install the editable package plus test extra, and run tests:

```powershell
git clone https://github.com/chetanaybuilder/Mon-01-Capstone-Ml-Toolkit.git
cd Mon-01-Capstone-Ml-Toolkit
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -v
```

The only runtime dependency is NumPy. The test extra installs `pytest`. If PowerShell script activation is restricted by local policy, invoke `.venv\Scripts\python.exe -m pip install -e ".[test]"` and `.venv\Scripts\python.exe -m pytest -v`.

<img src="./assets/divider-3d.svg" alt="" width="100%" />

## 8-month AI/ML engineering roadmap

| Month | Focus | Status |
|---|---|---|
| 1 | Python Zero to Hero, Data Stack &amp; Math | **COMPLETED** · This capstone |
| 2 | Classical ML &amp; Autograd | Upcoming |
| 3 | Transformers &amp; GPT | Upcoming |
| 4 | Fine-Tuning &amp; Alignment | Upcoming |
| 5 | Retrieval-Augmented Generation &amp; Agents | Upcoming |
| 6 | Multimodal AI | Upcoming |
| 7 | Reinforcement Learning &amp; Efficiency | Upcoming |
| 8 | Research Flagship Project | Upcoming |

<div align="center">

<img src="./assets/divider-3d.svg" alt="3D Divider" width="100%" />

### Built From First Principles By

**Chetanaybuilder**<br />
**16 Years Old Builder • Future Founder**

*Month 1 Capstone — 8-Month Deep AI/ML Engineering Roadmap*

</div>
