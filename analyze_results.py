"""
analyze_results.py
==================
ROLE: Post-run results analysis and visualization.

Generates 4 plots:
  1. Metric evolution per subspace (min_iou, miss_rate, class_error_rate)
  2. Error signature frequency (histogram)
  3. Coverage map: light_intensity_1 vs light_intensity_2 (colored by fail_rate)
  4. Validity rate per subspace (colored bars)

USAGE :
  python analyze_results.py
  python analyze_results.py --results-dir outputs/results --output-dir outputs/plots
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import yaml


# ═══════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════

def load_results(results_dir: str) -> List[Dict]:
    """Loads all subspace result JSON files."""
    results = []
    for fpath in sorted(Path(results_dir).glob("subspace_*.json")):
        try:
            with open(fpath) as f:
                results.append(json.load(f))
        except Exception as e:
            print(f"Warning: unable to load {fpath}: {e}")
    return results


def load_level_a_map(path: str) -> Dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


# ═══════════════════════════════════════════════════════════════
# Plot 1: Metric evolution
# ═══════════════════════════════════════════════════════════════

def plot_metric_evolution(results: List[Dict], out_dir: str):
    """
    3 sub-plots: min_iou, miss_rate, class_error_rate
    Displays mean + mean→p95 band.
    """
    metrics = [
        ("min_iou",          "Minimum IoU (↑ better)",          True),   # (nom, label, invert_p95)
        ("miss_rate",         "Missed detection rate (↓ better)", False),
        ("class_error_rate",  "Class error rate (↓ better)", False),
    ]

    fig, axes = plt.subplots(len(metrics), 1, figsize=(14, 3.5 * len(metrics)))
    fig.suptitle(
        "Metric evolution per subspace\n(LLM-Guided Subspace Testing)",
        fontsize=13, fontweight="bold"
    )

    for ax, (metric, label, invert) in zip(axes, metrics):
        means, p95s, iterations, fail_marks = [], [], [], []

        for i, r in enumerate(results):
            stats = r.get("metric_stats", {}).get(metric, {})
            if stats:
                means.append(stats.get("mean", 0))
                p95s.append(stats.get("p95", 0))
                iterations.append(i + 1)
                fail_marks.append(r.get("fail_rate", 0) > 0.3)

        if not iterations:
            ax.text(0.5, 0.5, "No data", ha="center", transform=ax.transAxes)
            continue

        color = "steelblue" if not invert else "seagreen"
        ax.plot(iterations, means, f"-o", color=color, label="Mean", markersize=5)
        ax.fill_between(iterations, means, p95s, alpha=0.15, color=color)
        ax.plot(iterations, p95s, "--", color=color, alpha=0.4, linewidth=1, label="P95")

        # Mark subspaces with high failure rate
        for i_idx, (it, mark) in enumerate(zip(iterations, fail_marks)):
            if mark:
                ax.axvline(it, color="red", alpha=0.1, linewidth=2)

        ax.set_ylabel(label, fontsize=9)
        ax.set_xlabel("Subspace #")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        if invert:
            ax.axhline(0.95, color="green", linestyle=":", linewidth=1.5,
                       label="Success threshold (0.95)")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "metric_evolution.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════
# Plot 2: Error signatures
# ═══════════════════════════════════════════════════════════════

def plot_error_signatures(results: List[Dict], out_dir: str):
    """Histogram of error signature frequency per subspace."""
    from collections import Counter
    sig_counts = Counter()
    for r in results:
        for sig in r.get("error_signatures", []):
            sig_counts[sig] += 1

    if not sig_counts:
        print("No error signature found.")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    sigs   = list(sig_counts.keys())
    counts = [sig_counts[s] for s in sigs]
    colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(sigs)))

    bars = ax.barh(sigs, counts, color=colors, edgecolor="white")
    ax.bar_label(bars, padding=4, fontsize=10)
    ax.set_xlabel("Number of affected subspaces")
    ax.set_title(
        "Error signature frequency\n(LLM-Guided Subspace Testing)",
        fontweight="bold"
    )
    ax.set_xlim(0, max(counts) * 1.25)
    ax.grid(True, alpha=0.2, axis="x")
    plt.tight_layout()

    out_path = os.path.join(out_dir, "error_signatures.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════
# Plot 3: Light coverage map
# ═══════════════════════════════════════════════════════════════

def plot_light_coverage(results: List[Dict], out_dir: str):
    """
    2D Scatter: light_intensity_1 vs light_intensity_2
    Points colored by subspace fail_rate.
    Shows which lighting zones are most problematic.
    """
    x_vals, y_vals, fail_rates, sizes = [], [], [], []

    for r in results:
        constraints = {
            c["name"]: (c["low"] + c["high"]) / 2.0
            for c in r.get("subspace", {}).get("constraints", [])
        }
        x = constraints.get("light_intensity_1")
        y = constraints.get("light_intensity_2")
        if x is None or y is None:
            continue
        x_vals.append(x)
        y_vals.append(y)
        fail_rates.append(r.get("fail_rate", 0.0))
        # Size proportional to failure count
        sizes.append(max(50, r.get("fail_count", 1) * 30))

    if not x_vals:
        print("Not enough data for light coverage map.")
        return

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(
        x_vals, y_vals,
        c=fail_rates,
        s=sizes,
        cmap="YlOrRd",
        vmin=0, vmax=1,
        edgecolors="black",
        linewidths=0.5,
        alpha=0.8,
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Subspace failure rate", fontsize=10)

    ax.set_xlabel("Light intensity group 1 (lux)", fontsize=11)
    ax.set_ylabel("Light intensity group 2 (lux)", fontsize=11)
    ax.set_title(
        "Lighting space coverage\n(colored by failure rate)",
        fontweight="bold"
    )
    ax.grid(True, alpha=0.3)

    # Add IDs of worst subspaces
    worst_indices = sorted(
        range(len(fail_rates)), key=lambda i: fail_rates[i], reverse=True
    )[:3]
    for i in worst_indices:
        subspace_id = results[i].get("subspace", {}).get("id", "?")
        ax.annotate(
            subspace_id,
            (x_vals[i], y_vals[i]),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=8,
            color="darkred",
        )

    plt.tight_layout()
    out_path = os.path.join(out_dir, "light_coverage.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════
# Plot 4: Validity rate
# ═══════════════════════════════════════════════════════════════

def plot_validity_rates(results: List[Dict], out_dir: str):
    """Colored bars: scene validity rate per subspace."""
    rates      = [r.get("valid_rate", 0.0) for r in results]
    fail_rates = [r.get("fail_rate",  0.0) for r in results]
    iterations = list(range(1, len(results) + 1))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6))
    fig.suptitle("Validity and failures per subspace", fontweight="bold")

    # Sub-plot 1: physical validity rate
    colors_v = [
        "#2ecc71" if v >= 0.7 else "#e67e22" if v >= 0.4 else "#e74c3c"
        for v in rates
    ]
    ax1.bar(iterations, rates, color=colors_v, edgecolor="white", linewidth=0.3)
    ax1.axhline(0.7, color="gray", linestyle="--", linewidth=1)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Valid scene rate")
    ax1.set_title("Physical validity rate of generated scenes")
    ax1.grid(True, alpha=0.2, axis="y")
    patches = [
        mpatches.Patch(color="#2ecc71", label="≥70% valid"),
        mpatches.Patch(color="#e67e22", label="40–70% valid"),
        mpatches.Patch(color="#e74c3c", label="<40% valid"),
    ]
    ax1.legend(handles=patches, fontsize=8)

    # Sub-plot 2: model failure rate
    colors_f = [
        "#e74c3c" if f >= 0.5 else "#e67e22" if f >= 0.2 else "#2ecc71"
        for f in fail_rates
    ]
    ax2.bar(iterations, fail_rates, color=colors_f, edgecolor="white", linewidth=0.3)
    ax2.axhline(0.3, color="gray", linestyle="--", linewidth=1,
                label="Interest threshold (30% failures)")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Model failure rate")
    ax2.set_xlabel("Subspace #")
    ax2.set_title("Detection failure rate per subspace")
    ax2.grid(True, alpha=0.2, axis="y")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "validity_rates.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════
# Textual summary of the final Level A Map
# ═══════════════════════════════════════════════════════════════

def print_level_a_map_summary(level_a_map: Dict):
    """Displays a readable summary of the final Level A Map."""
    print("\n" + "=" * 55)
    print("FINAL LEVEL A MAP — Semantic memory")
    print("=" * 55)
    print(f"Iterations : {level_a_map.get('iteration', '?')}")
    print(f"Strategy   : {level_a_map.get('next_action', '?')}")
    print(f"Rationale  : {level_a_map.get('next_action_rationale', '')}")

    fault_regions = level_a_map.get("fault_regions", [])
    if fault_regions:
        print(f"\nDiscovered failure regions ({len(fault_regions)}):")
        for fr in fault_regions:
            print(f"  [{fr.get('region', '?')}]")
            print(f"    Hypothesis: {fr.get('hypothesis', '')}")
            print(f"    Evidence  : {fr.get('evidence', '')}")

    gaps = level_a_map.get("coverage_gaps", [])
    if gaps:
        print(f"\nAreas still to explore ({len(gaps)}):")
        for g in gaps:
            print(f"  - {g}")

    frontier = level_a_map.get("frontier", {})
    if frontier:
        print(f"\nFrontier (worst subspaces per metric):")
        for metric, sid in frontier.items():
            print(f"  {metric}: subspace {sid}")

    print("=" * 55)


# ═══════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="LLM Subspace Testing results analysis"
    )
    parser.add_argument("--results-dir",  default="outputs/results")
    parser.add_argument("--level-a-map",  default="outputs/level_a_map.yaml")
    parser.add_argument("--output-dir",   default="outputs/plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    results = load_results(args.results_dir)
    if not results:
        print(f"No results found in {args.results_dir}")
        return

    print(f"Analyzing {len(results)} subspaces...")

    plot_metric_evolution(results, args.output_dir)
    plot_error_signatures(results, args.output_dir)
    plot_light_coverage(results, args.output_dir)
    plot_validity_rates(results, args.output_dir)

    level_a_map = load_level_a_map(args.level_a_map)
    if level_a_map:
        print_level_a_map_summary(level_a_map)

    print(f"\nAll plots saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
