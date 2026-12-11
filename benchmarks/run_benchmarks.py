"""Time the public ml-toolkit operations and refresh the README chart."""

from __future__ import annotations

import platform
import statistics
import time
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape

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
    """Build a self-contained 3D-styled SVG chart from measured runtimes."""
    optimizer_max = max(optimizer_times.values())
    task_min = min(task_times.values())
    task_max = max(task_times.values())
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="500" viewBox="0 0 1200 500" role="img" aria-labelledby="title desc">',
        "<title id=\"title\">Measured ml-toolkit microbenchmarks</title>",
        "<desc id=\"desc\">Isometric neon runtime bars compare optimizer workloads and individual toolkit tasks; core task bars use a logarithmic scale.</desc>",
        """<defs>
<linearGradient id="bg" x2="1" y2="1"><stop stop-color="#08111f"/><stop offset=".58" stop-color="#111a30"/><stop offset="1" stop-color="#201630"/></linearGradient>
<linearGradient id="plate" x2="1" y2="1"><stop stop-color="#172943"/><stop offset=".55" stop-color="#101b30"/><stop offset="1" stop-color="#211b35"/></linearGradient>
<linearGradient id="cyan" x2="1"><stop stop-color="#22d3ee"/><stop offset="1" stop-color="#818cf8"/></linearGradient>
<linearGradient id="cyanTop" x2="0" y2="1"><stop stop-color="#a5f3fc"/><stop offset="1" stop-color="#38bdf8"/></linearGradient>
<linearGradient id="pink" x2="1"><stop stop-color="#f472b6"/><stop offset="1" stop-color="#818cf8"/></linearGradient>
<linearGradient id="pinkTop" x2="0" y2="1"><stop stop-color="#fbcfe8"/><stop offset="1" stop-color="#c084fc"/></linearGradient>
<radialGradient id="glow"><stop stop-color="#38bdf8" stop-opacity=".24"/><stop offset="1" stop-color="#38bdf8" stop-opacity="0"/></radialGradient>
<filter id="shadow" x="-.2" y="-.3" width="1.5" height="1.8"><feGaussianBlur in="SourceAlpha" stdDeviation="10" result="blur"/><feOffset dy="12" result="offset"/><feComponentTransfer><feFuncA type="linear" slope=".45"/></feComponentTransfer><feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge><feDropShadow dx="0" dy="10" stdDeviation="9" flood-color="#02040a" flood-opacity=".5"/></filter>
<filter id="shine"><feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
<pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M24 0H0V24" fill="none" stroke="#67dfff" stroke-opacity=".08"/></pattern>
</defs>""",
        '<rect width="1200" height="500" rx="26" fill="url(#bg)"/>',
        '<circle cx="960" cy="210" r="290" fill="url(#glow)"/>',
        '<path d="M0 416 1200 342v158H0Z" fill="#060a13" opacity=".42"/>',
        '<g fill="none" stroke="#526785" stroke-opacity=".24"><path d="M0 454 1200 374"/><path d="M140 500 480 380"/><path d="M900 500 1160 405"/></g>',
        '<g filter="url(#shadow)">',
        '<path d="M78 83 1116 83 1150 102 1150 447 1116 466 78 466 48 447 48 103Z" fill="#060a13" stroke="#38bdf8" stroke-opacity=".38" stroke-width="2"/>',
        '<path d="M48 103 78 83 1150 102 1116 121 78 121Z" fill="#182744" stroke="#818cf8" stroke-opacity=".58"/>',
        '<path d="M48 103 78 121 78 466 48 447Z" fill="#0b1528" stroke="#38bdf8" stroke-opacity=".4"/>',
        '<path d="M78 121 1116 121 1116 466 78 466Z" fill="url(#plate)" stroke="#38bdf8" stroke-opacity=".24"/>',
        '<path d="M1116 121 1150 102 1150 447 1116 466Z" fill="#11152b" stroke="#818cf8" stroke-opacity=".48"/>',
        '<path d="M78 121H1116M78 466H1116" fill="none" stroke="#38bdf8" stroke-opacity=".3"/>',
        "</g>",
        '<path d="M94 139H1097V411H94Z" fill="url(#grid)" opacity=".55"/>',
        '<g font-family="Inter,Segoe UI,Arial,sans-serif">',
        '<text x="96" y="56" fill="#f3f8ff" font-size="24" font-weight="800" letter-spacing=".5">MEASURED RUNTIME</text>',
        '<text x="98" y="76" fill="#9db0ca" font-size="11" letter-spacing="1.3">MEDIAN OF 7 SAMPLES · LOCAL MICROBENCHMARK</text>',
        '<rect x="889" y="39" width="218" height="28" rx="14" fill="#10243a" stroke="#38bdf8" stroke-opacity=".55"/>',
        '<circle cx="906" cy="53" r="4" fill="#67e8f9" filter="url(#shine)"/>',
        '<text x="920" y="57" fill="#c5eaff" font-size="10" font-weight="700" letter-spacing="1">NUMPY · FIRST PRINCIPLES</text>',
        '<path d="M603 146V391" stroke="#50627e" stroke-opacity=".55"/>',
        '<rect x="95" y="143" width="18" height="3" rx="1.5" fill="#67e8f9"/>',
        '<text x="121" y="149" fill="#67e8f9" font-size="12" font-weight="700" letter-spacing="1.1">OPTIMIZERS</text>',
        '<text x="121" y="169" fill="#8ea3c0" font-size="10">512 PARAMETERS · 300 UPDATES</text>',
        '<rect x="632" y="143" width="18" height="3" rx="1.5" fill="#f0abfc"/>',
        '<text x="658" y="149" fill="#f0abfc" font-size="12" font-weight="700" letter-spacing="1.1">CORE TASKS</text>',
        '<text x="658" y="169" fill="#8ea3c0" font-size="10">LOG-SCALE BARS · DISTINCT WORKLOADS</text>',
    ]

    def append_bar(x: int, y: int, width: float, track_width: int, color: str, top_color: str) -> None:
        bar_width = max(1.0, min(width, float(track_width)))
        rows.extend(
            [
                f'<path d="M{x} {y}l8 -6h{track_width}l-8 6Z" fill="#243750"/>',
                f'<rect x="{x}" y="{y}" width="{track_width}" height="12" fill="#142137"/>',
                f'<path d="M{x + track_width} {y}l8 -6v12l-8 6Z" fill="#0d1728"/>',
                f'<path d="M{x} {y}l8 -6h{bar_width:.1f}l-8 6Z" fill="url(#{top_color})"/>',
                f'<rect x="{x}" y="{y}" width="{bar_width:.1f}" height="12" fill="url(#{color})"/>',
                f'<path d="M{x + bar_width:.1f} {y}l8 -6v12l-8 6Z" fill="url(#{color})"/>',
                f'<path d="M{x + 2} {y + 2}h{max(0.0, bar_width - 5):.1f}" stroke="#fff" stroke-opacity=".27"/>',
                f'<circle cx="{x + bar_width + 8:.1f}" cy="{y - 3}" r="2.2" fill="#e0fbff" filter="url(#shine)">'
                '<animate attributeName="opacity" values=".35;1;.35" dur="2.6s" repeatCount="indefinite"/></circle>',
            ]
        )

    for index, (name, value) in enumerate(optimizer_times.items()):
        y = 201 + index * 49
        width = 205 * value / optimizer_max
        rows.extend(
            [
                f'<text x="98" y="{y + 8}" fill="#dbeafe" font-size="12">{escape(name)}</text>',
            ]
        )
        append_bar(259, y, width, 205, "cyan", "cyanTop")
        rows.append(
            f'<text x="494" y="{y + 8}" fill="#e2e8f0" font-size="12" '
            f'font-weight="700">{value:.2f} ms</text>'
        )

    for index, (name, value) in enumerate(task_times.items()):
        y = 220 + index * 70
        if task_max == task_min:
            width = 180.0
        else:
            fraction = np.log(value / task_min) / np.log(task_max / task_min)
            width = 40 + 140 * fraction
        rows.extend(
            [
                f'<text x="658" y="{y + 8}" fill="#dbeafe" font-size="11">{escape(name)}</text>',
            ]
        )
        append_bar(838, y, width, 180, "pink", "pinkTop")
        rows.append(
            f'<text x="1092" y="{y + 8}" text-anchor="end" fill="#e2e8f0" '
            f'font-size="12" font-weight="700">{value:.2f} ms</text>'
        )

    rows.extend(
        [
            '<path d="M98 392H1093" stroke="#43536e" stroke-opacity=".45"/>',
            '<text x="99" y="408" fill="#91a5c1" font-size="10">PCA: 1,000×16, 4 components · Gaussian NB: fit + predict 1,000×8 / 3 classes · GradCheck: 64 parameters</text>',
            '<text x="99" y="426" fill="#91a5c1" font-size="10">Compare only within the optimizer group. Single-machine observation, not a performance guarantee.</text>',
            "</g>",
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
