"""Time the public ml-toolkit operations and refresh the README chart."""

from __future__ import annotations

import platform
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ml_toolkit import (
    adam,
    check_gradient,
    fit_gaussian_nb,
    fit_transform_pca,
    gradient_descent,
    momentum_optimizer,
    predict_gaussian_nb,
    rmsprop,
)

REPEATS = 7
BATCH_SIZE = 3
OPTIMIZER_STEPS = 300
OPTIMIZER_SIZE = 512


def measure(operation: Callable[[], object]) -> float:
    """Return median runtime in milliseconds after two warmup runs."""
    for _ in range(2):
        for _ in range(BATCH_SIZE):
            operation()
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for _ in range(BATCH_SIZE):
            operation()
        samples.append((time.perf_counter() - start) * 1000 / BATCH_SIZE)
    return statistics.median(samples)


def make_chart(optimizer_times: dict[str, float], task_times: dict[str, float]) -> str:
    """Build a self-contained SVG chart from measured median runtimes."""
    optimizer_max = max(optimizer_times.values())
    task_min = min(task_times.values())
    task_max = max(task_times.values())
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="420" viewBox="0 0 1040 420" role="img" aria-labelledby="title desc">',
        "<title id=\"title\">Measured ml-toolkit microbenchmarks</title>",
        "<desc id=\"desc\">Median runtime comparison for optimizer workloads and individual toolkit tasks.</desc>",
        "<defs><linearGradient id=\"cyan\" x2=\"1\"><stop stop-color=\"#22d3ee\"/><stop offset=\"1\" stop-color=\"#818cf8\"/></linearGradient><linearGradient id=\"pink\" x2=\"1\"><stop stop-color=\"#f472b6\"/><stop offset=\"1\" stop-color=\"#818cf8\"/></linearGradient></defs>",
        '<rect width="1040" height="420" rx="22" fill="#0b1322"/>',
        '<text x="34" y="42" fill="#f3f8ff" font-family="Segoe UI,Arial,sans-serif" font-size="20" font-weight="700">Measured Runtime · Median of 7 Samples</text>',
        '<path d="M520 68V355" stroke="#43536e" stroke-opacity=".65"/>',
        '<text x="34" y="82" fill="#67e8f9" font-family="Segoe UI,Arial,sans-serif" font-size="12" font-weight="700">OPTIMIZERS · 512 PARAMETERS × 300 UPDATES</text>',
        '<text x="544" y="82" fill="#f0abfc" font-family="Segoe UI,Arial,sans-serif" font-size="12" font-weight="700">CORE TASKS · LOG-SCALE BARS</text>',
    ]

    for index, (name, value) in enumerate(optimizer_times.items()):
        y = 124 + index * 52
        width = 250 * value / optimizer_max
        rows.extend(
            [
                f'<text x="36" y="{y + 5}" fill="#dbeafe" font-family="Segoe UI,Arial,sans-serif" font-size="13">{name}</text>',
                f'<rect x="162" y="{y - 11}" width="250" height="17" rx="8" fill="#1c2a40"/>',
                f'<rect x="162" y="{y - 11}" width="{width:.1f}" height="17" rx="8" fill="url(#cyan)"/>',
                f'<text x="421" y="{y + 5}" fill="#e2e8f0" font-family="Segoe UI,Arial,sans-serif" font-size="12">{value:.2f} ms</text>',
            ]
        )

    for index, (name, value) in enumerate(task_times.items()):
        y = 139 + index * 64
        if task_max == task_min:
            width = 230.0
        else:
            fraction = np.log(value / task_min) / np.log(task_max / task_min)
            width = 45 + 155 * fraction
        rows.extend(
            [
                f'<text x="544" y="{y + 5}" fill="#dbeafe" font-family="Segoe UI,Arial,sans-serif" font-size="12">{name}</text>',
                f'<rect x="734" y="{y - 11}" width="200" height="17" rx="8" fill="#1c2a40"/>',
                f'<rect x="734" y="{y - 11}" width="{width:.1f}" height="17" rx="8" fill="url(#pink)"/>',
                f'<text x="958" y="{y + 5}" text-anchor="end" fill="#e2e8f0" font-family="Segoe UI,Arial,sans-serif" font-size="12">{value:.2f} ms</text>',
            ]
        )

    rows.extend(
        [
            '<text x="34" y="384" fill="#91a5c1" font-family="Segoe UI,Arial,sans-serif" font-size="11">PCA: 1,000×16, 4 components · Gaussian NB: fit + predict 1,000×8 / 3 classes · GradCheck: 64 parameters</text>',
            '<text x="34" y="402" fill="#91a5c1" font-family="Segoe UI,Arial,sans-serif" font-size="10">Different workloads; compare only within the optimizer group. Single-machine microbenchmark, not a performance guarantee.</text>',
            "</svg>",
        ]
    )
    return "\n".join(rows)


def main() -> None:
    """Run reproducible workloads and write the chart asset."""
    rng = np.random.default_rng(42)
    initial = np.ones(OPTIMIZER_SIZE, dtype=float)
    gradient = lambda weights: 2 * weights

    def run_adam() -> None:
        weights = initial.copy()
        first = np.zeros_like(weights)
        second = np.zeros_like(weights)
        for step in range(1, OPTIMIZER_STEPS + 1):
            weights, first, second = adam(
                weights, gradient(weights), first, second, t=step
            )

    optimizer_work = {
        "Gradient descent": lambda: gradient_descent(
            gradient, initial, steps=OPTIMIZER_STEPS
        ),
        "Momentum": lambda: momentum_optimizer(
            gradient, initial, steps=OPTIMIZER_STEPS
        ),
        "RMSProp": lambda: rmsprop(gradient, initial, steps=OPTIMIZER_STEPS),
        "Adam": run_adam,
    }

    pca_data = rng.normal(size=(1000, 16))
    nb_data = rng.normal(size=(1000, 8))
    nb_labels = np.arange(1000) % 3
    gradient_parameters = rng.normal(size=64)
    gradient_loss = lambda values: np.sum(values**2)
    gradient_exact = 2 * gradient_parameters
    task_work = {
        "PCA fit-transform": lambda: fit_transform_pca(pca_data, 4),
        "Gaussian NB fit + predict": lambda: predict_gaussian_nb(
            nb_data, fit_gaussian_nb(nb_data, nb_labels)
        ),
        "Gradient check": lambda: check_gradient(
            gradient_loss, gradient_parameters, gradient_exact
        ),
    }
    optimizer_times = {name: measure(work) for name, work in optimizer_work.items()}
    task_times = {name: measure(work) for name, work in task_work.items()}

    output = Path(__file__).resolve().parents[1] / "assets" / "benchmark-results.svg"
    output.write_text(make_chart(optimizer_times, task_times), encoding="utf-8")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | {platform.platform()}")
    print(
        f"Median of {REPEATS} samples, {BATCH_SIZE} calls/sample; "
        f"2 warmup batches; optimizer size={OPTIMIZER_SIZE}, updates={OPTIMIZER_STEPS}"
    )
    for name, value in {**optimizer_times, **task_times}.items():
        print(f"{name}: {value:.2f} ms")
    print(f"Wrote {output.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
