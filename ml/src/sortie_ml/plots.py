"""Small PNG plots from metrics.json: confusion matrices and detection latency.

python -m sortie_ml.plots --metrics RESULTS_DIR/metrics.json --out docs/images/nav-detector
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sortie.sensors.scenario import CLASS_NAMES  # noqa: E402

DPI = 110
SPLITS = (("in_distribution_test", "in-distribution test"), ("ood", "out-of-distribution"))


def confusion_figure(metrics: dict, model: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, (key, title) in zip(axes, SPLITS, strict=True):
        matrix = np.array(metrics[key]["windows"][model]["confusion"], dtype=float)
        rows = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                color = "white" if rows[i, j] > 0.6 else "black"
                ax.text(j, i, f"{rows[i, j]:.2f}", ha="center", va="center", color=color)
        ax.set_xticks(range(3), CLASS_NAMES)
        ax.set_yticks(range(3), CLASS_NAMES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{model}: {title}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def latency_figure(metrics: dict, models: list[str], path: Path, persistence: int = 3) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, attack in zip(axes, ("jammed", "spoofed"), strict=True):
        x = np.arange(len(models))
        for offset, (key, title) in zip((-0.2, 0.2), SPLITS, strict=True):
            stream = metrics[key]["streaming"]
            values = [
                stream[m][f"persistence_{persistence}"]["latency"][attack].get("median_sec") or 0
                for m in models
            ]
            ax.bar(x + offset, values, width=0.4, label=title)
        ax.set_xticks(x, models, rotation=20, fontsize=8)
        ax.set_title(f"{attack}: median detection latency", fontsize=10)
        ax.set_ylabel("seconds after onset")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plots from metrics.json")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    metrics = json.loads(args.metrics.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    models = list(metrics["in_distribution_test"]["windows"])
    for model in (m for m in ("cnn_full", "gbm_full") if m in models):
        confusion_figure(metrics, model, args.out / f"confusion_{model}.png")
    latency_figure(metrics, models, args.out / "latency.png")
    print(f"plots in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
