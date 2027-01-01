"""Round-2 figures: v1 vs v2 false alarms, OOD spoofing detection, and sim-vs-real statistics.

  python -m sortie_ml.plots_v2 --v1 ml/results/v1 --v2 ml/results/v2 --out docs/images/nav-detector

Reads v1/metrics.json, v2/summary.json, v2/real_px4_{dev,test}.json (round-2 models),
v2/real_px4_{dev,test}_v1.json (milestone-1 models, from px4.v1_compat) and v2/realism_dev.json.
Error bars are bootstrap 95 % confidence intervals over flights; v1 has one seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DPI = 110
V1_COLOR, V2_COLOR, REAL_COLOR = "#8c8c8c", "#1f77b4", "#d55e00"
PX4_MODELS: tuple[str, ...] = ("gbm_px4", "logreg_px4", "cnn_px4")
ALL_MODELS: tuple[str, ...] = ("gbm_full", "logreg_full", "cnn_full", *PX4_MODELS)
RATE_FLOOR = 0.05  # plotted value for "no alarms", so a log axis can show it
REALISM_STATS: tuple[tuple[str, str], ...] = (
    ("sats_median", "satellites used"),
    ("hdop_median", "HDOP"),
    ("sat_changes_per_min", "satellite-count changes / min"),
    ("resid_p50_mps", "GNSS-vs-air residual, median"),
    ("resid_p90_mps", "GNSS-vs-air residual, p90"),
    ("wind_change_10s_p50_mps", "wind-estimate change in 10 s"),
    ("airspeed_hf_std_mps", "airspeed jitter"),
    ("pos_vs_vel_step_p50_m", "position step vs velocity"),
    ("imu_vs_gnss_1s_p50_mps", "IMU vs GNSS velocity, 1 s"),
)


def _v1_rate(metrics: dict, split: str, model: str) -> dict:
    cell = metrics[split]["streaming"][model]["persistence_3"]["false_alarms"]
    return {"mean": cell["per_flight_hour"]}


def _bar(ax, x: float, cell: dict | None, color: str, width: float) -> None:
    if not cell or cell.get("mean") is None:
        return
    value = top = max(cell["mean"], RATE_FLOOR)
    ax.bar(x, value, width=width, color=color)
    if "ci_low" in cell:
        low, top = max(cell["ci_low"], RATE_FLOOR), max(cell["ci_high"], value)
        ax.plot([x, x], [low, top], color="black", linewidth=1)
    ax.text(x, top * 1.12, f"{cell['mean']:.1f}", ha="center", va="bottom", fontsize=7)


def false_alarm_figure(results: dict, path: Path) -> None:
    """False alarms per flight-hour for the models that run on real logs, v1 vs v2."""
    panels = (
        ("sim in-distribution", "in_distribution_test", None),
        ("sim OOD", "ood", None),
        ("real logs (development)", None, "dev"),
        ("real logs (fresh)", None, "test"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    for ax, (title, split, real) in zip(axes, panels, strict=True):
        for i, model in enumerate(PX4_MODELS):
            if split:
                old = _v1_rate(results["v1"], split, model)
                new = results["v2"][split][model]["false_alarms_per_hour"]
            else:
                old = results.get(f"real_{real}_v1", {}).get(model)
                new = results.get(f"real_{real}", {}).get("summary", {}).get(model)
            _bar(ax, i - 0.2, old, V1_COLOR, 0.38)
            _bar(ax, i + 0.2, new, V2_COLOR, 0.38)
        ax.set_xticks(range(len(PX4_MODELS)), [m.removesuffix("_px4") for m in PX4_MODELS])
        ax.set_title(title, fontsize=9)
        ax.set_yscale("log")
    axes[0].set_ylabel("false alarms per flight-hour (log)")
    axes[0].bar(0, 0, color=V1_COLOR, label="milestone 1")
    axes[0].bar(0, 0, color=V2_COLOR, label="round 2 (5 seeds, 1/h budget in sim)")
    axes[0].set_ylim(RATE_FLOOR / 2, 600)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def ood_spoof_figure(results: dict, path: Path) -> None:
    """Share of OOD spoofed flights detected, v1 vs v2, every model."""
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    for i, model in enumerate(ALL_MODELS):
        old = results["v1"]["ood"]["streaming"][model]["persistence_3"]["latency"]["spoofed"]
        new = results["v2"]["ood"][model]["detected"]["spoofed"]
        ax.bar(i - 0.2, 100 * old["detected_frac"], width=0.38, color=V1_COLOR)
        ax.bar(i + 0.2, 100 * new["mean"], width=0.38, color=V2_COLOR)
        ax.plot([i + 0.2] * 2, [100 * new["ci_low"], 100 * new["ci_high"]], color="black", lw=1)
        ax.text(
            i - 0.2,
            100 * old["detected_frac"] + 1.5,
            f"{100 * old['detected_frac']:.0f}",
            ha="center",
            fontsize=7,
        )
        ax.text(
            i + 0.2, 100 * new["ci_high"] + 1.5, f"{100 * new['mean']:.0f}", ha="center", fontsize=7
        )
    ax.set_xticks(range(len(ALL_MODELS)), ALL_MODELS, fontsize=8)
    ax.set_ylabel("OOD spoofed flights detected (%)")
    ax.set_ylim(0, 110)
    ax.bar(0, 0, color=V1_COLOR, label="milestone 1 (its own OOD set)")
    ax.bar(0, 0, color=V2_COLOR, label="round 2 (v2 OOD set, 5 seeds)")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def realism_figure(realism: dict, path: Path) -> None:
    """Each statistic as a ratio to the real-log median: real spread, sim v1, sim v2."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for row, (key, _label) in enumerate(REALISM_STATS):
        real = realism["real"][key]
        scale = real["median"] if real["median"] > 0 else 1.0
        ax.plot(
            [real["p10"] / scale, real["p90"] / scale],
            [row, row],
            color=REAL_COLOR,
            lw=5,
            alpha=0.35,
            solid_capstyle="butt",
        )
        ax.plot(1.0, row, "|", color=REAL_COLOR, markersize=12)
        for source, color, marker in (("sim_v1", V1_COLOR, "o"), ("sim_v2", V2_COLOR, "D")):
            if source in realism:
                ax.plot(realism[source][key]["median"] / scale, row, marker, color=color)
    ax.set_yticks(range(len(REALISM_STATS)), [label for _key, label in REALISM_STATS], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("ratio to the real-log median (log scale; band = real 10th-90th percentile)")
    ax.plot([], [], "o", color=V1_COLOR, label="sim, milestone 1")
    ax.plot([], [], "D", color=V2_COLOR, label="sim, round 2")
    ax.plot([], [], "|", color=REAL_COLOR, markersize=12, label="real logs (5 development)")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def load_results(v1_dir: Path, v2_dir: Path) -> dict:
    results = {
        "v1": json.loads((v1_dir / "metrics.json").read_text()),
        "v2": json.loads((v2_dir / "summary.json").read_text()),
    }
    optional = ("real_dev", "real_test", "real_dev_v1", "real_test_v1")
    for key in optional:
        path = v2_dir / f"real_px4_{key.removeprefix('real_')}.json"
        if path.exists():
            results[key] = json.loads(path.read_text())
    realism = v2_dir / "realism_dev.json"
    if realism.exists():
        results["realism"] = json.loads(realism.read_text())
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round-2 plots")
    parser.add_argument("--v1", type=Path, required=True, help="ml/results/v1")
    parser.add_argument("--v2", type=Path, required=True, help="ml/results/v2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        results = load_results(args.v1, args.v2)
    except (OSError, ValueError) as exc:
        parser.error(f"can't read results: {exc}")
    args.out.mkdir(parents=True, exist_ok=True)
    false_alarm_figure(results, args.out / "r2_false_alarms.png")
    ood_spoof_figure(results, args.out / "r2_ood_spoofing.png")
    if "realism" in results:
        realism_figure(results["realism"], args.out / "r2_sim_vs_real.png")
    print(f"plots in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
