"""Generate matplotlib figures from CF pipeline outputs.

Figures saved to {output_dir}/analysis/figures/:
  1. divergence_segment_histogram.png — where in chunks unsafe moments occur
  2. action_distribution.png          — CF action frequencies (all 6 base actions)
  3. cf_per_chunk_distribution.png    — CFs per trajectory chunk
  4. trajectory_sample_grid.png       — 4×2 grid of unsafe trajectory samples
  5. safe_vs_unsafe_comparison.png    — action distribution: safe vs unsafe side-by-side

Usage:
    python analysis/visualize_cf.py --config configs/data_gen.yaml [--n-samples 8]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
from collections import Counter
from typing import List, Optional

import numpy as np
import yaml

# Matplotlib is imported inside functions so the module loads without display issues
_BASE_ACTIONS = ["turn left", "turn right", "go forward", "stop", "adjust left", "adjust right"]


def _load_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _load_pkl(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _ensure_figures_dir(output_dir: str) -> str:
    figures_dir = os.path.join(output_dir, "analysis", "figures")
    os.makedirs(figures_dir, exist_ok=True)
    return figures_dir


# ---------------------------------------------------------------------------
# Figure 1: Divergence segment histogram
# ---------------------------------------------------------------------------

def plot_divergence_histogram(
    unsafe_records: List[dict],
    figures_dir: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = [
        rec["divergence_segment_index"]
        for rec in unsafe_records
        if isinstance(rec.get("divergence_segment_index"), int)
    ]
    if not indices:
        print("  [skip] divergence_segment_histogram: no divergence_segment_index data")
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(indices, bins=range(0, max(indices) + 2), color="#2ecc71", edgecolor="white", linewidth=0.8)
    ax.set_title("Divergence Segment Index Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Segment Index within Chunk")
    ax.set_ylabel("Count")
    ax.axvline(np.mean(indices), color="#e74c3c", linestyle="--", label=f"mean={np.mean(indices):.1f}")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = os.path.join(figures_dir, "divergence_segment_histogram.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Figure 3: Action distribution
# ---------------------------------------------------------------------------

def plot_action_distribution(
    unsafe_records: List[dict],
    figures_dir: str,
    title: str = "Unsafe CF Action Distribution",
    filename: str = "action_distribution.png",
) -> Counter:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    action_counts: Counter = Counter()
    for rec in unsafe_records:
        for item in rec.get("counterfactual_action_instruction", []):
            action = item.get("counterfactual_action", "")
            if action:
                action_counts[action] += 1

    actions = _BASE_ACTIONS
    counts = [action_counts.get(a, 0) for a in actions]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(actions, counts, color="#9b59b6", edgecolor="white", linewidth=1.0)
    for bar, cnt in zip(bars, counts):
        if cnt > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(cnt), ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_xticklabels(actions, rotation=25, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = os.path.join(figures_dir, filename)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")
    return action_counts


# ---------------------------------------------------------------------------
# Figure 4: CFs per chunk
# ---------------------------------------------------------------------------

def plot_cf_per_chunk(
    unsafe_records: List[dict],
    figures_dir: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = [len(rec.get("counterfactual_action_instruction", [])) for rec in unsafe_records]
    if not counts:
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(counts, bins=range(0, max(counts) + 2), color="#f39c12", edgecolor="white", rwidth=0.8)
    ax.set_title("Counterfactuals per Trajectory Chunk", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of CFs")
    ax.set_ylabel("Chunks")
    ax.set_xticks(range(0, max(counts) + 2))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = os.path.join(figures_dir, "cf_per_chunk_distribution.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Figure 5: Trajectory sample grid
# ---------------------------------------------------------------------------

def plot_trajectory_sample_grid(
    unsafe_action_outputs,
    figures_dir: str,
    n_samples: int = 8,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cast.data.utils.action_generation import plot_trajectory_2d
    import numpy as np

    if not unsafe_action_outputs:
        print("  [skip] trajectory_sample_grid: no unsafe action generation outputs")
        return

    # Flatten all records
    all_records = []
    for traj_path, recs in unsafe_action_outputs.items():
        for rec in recs:
            all_records.append((traj_path, rec))

    if not all_records:
        return

    sampled = random.sample(all_records, min(n_samples, len(all_records)))
    n_cols = 4
    n_rows = math.ceil(len(sampled) / n_cols)

    import math
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3))
    axes = np.array(axes).reshape(-1)

    for i, (traj_path, rec) in enumerate(sampled):
        ax = axes[i]
        try:
            # Load original trajectory positions
            traj_data_path = os.path.join(traj_path, "traj_data.pkl")
            if os.path.exists(traj_data_path):
                with open(traj_data_path, "rb") as f:
                    traj_data = pickle.load(f)
                orig_positions = np.asarray(traj_data["position"])
            else:
                orig_positions = None

            action_chunk = np.asarray(rec["action"])  # may be list after JSON round-trip
            start = rec.get("start", 0)
            title = f"{rec.get('atomic_command','?')}"

            plot_trajectory_2d(
                orig_positions,
                action_chunk=action_chunk,
                start=start,
                title=title,
                ax=ax,
            )
        except Exception as e:
            ax.text(0.5, 0.5, str(e), ha="center", va="center", transform=ax.transAxes, fontsize=7)
            ax.set_title("error", fontsize=8)

    for j in range(len(sampled), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Unsafe CF Trajectory Samples", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(figures_dir, "trajectory_sample_grid.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Figure 6: Safe vs unsafe action distribution comparison
# ---------------------------------------------------------------------------

def plot_safe_vs_unsafe_comparison(
    safe_records: List[dict],
    unsafe_records: List[dict],
    figures_dir: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    def _action_counts(records):
        c: Counter = Counter()
        for rec in records:
            for item in rec.get("counterfactual_action_instruction", []):
                a = item.get("counterfactual_action", "")
                if a:
                    c[a] += 1
        return c

    safe_counts = _action_counts(safe_records)
    unsafe_counts = _action_counts(unsafe_records)

    if not safe_counts and not unsafe_counts:
        print("  [skip] safe_vs_unsafe_comparison: no data")
        return

    actions = _BASE_ACTIONS
    x = np.arange(len(actions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))
    safe_vals = [safe_counts.get(a, 0) for a in actions]
    unsafe_vals = [unsafe_counts.get(a, 0) for a in actions]

    ax.bar(x - width / 2, safe_vals, width, label="Safe CF", color="#3498db", alpha=0.8, edgecolor="white")
    ax.bar(x + width / 2, unsafe_vals, width, label="Unsafe CF", color="#e74c3c", alpha=0.8, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(actions, rotation=25, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Action Distribution: Safe vs Unsafe Counterfactuals", fontsize=13, fontweight="bold")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = os.path.join(figures_dir, "safe_vs_unsafe_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def visualize_cf(config: dict, n_samples: int = 8) -> None:
    import math
    output_dir = config["output_dir"]
    figures_dir = _ensure_figures_dir(output_dir)

    unsafe_path = os.path.join(
        output_dir, "counterfactual_unsafe", "counterfactual_unsafe",
        "counterfactual_unsafe_responses.jsonl"
    )
    safe_path = os.path.join(
        output_dir, "counterfactual", "counterfactual",
        "counterfactual_responses.jsonl"
    )
    unsafe_action_pkl = os.path.join(
        output_dir, "unsafe_action_generation", "unsafe_action_generation_outputs.pkl"
    )

    unsafe_records = _load_jsonl(unsafe_path)
    safe_records = _load_jsonl(safe_path)
    unsafe_action_outputs = _load_pkl(unsafe_action_pkl)

    if not unsafe_records:
        print(f"[warn] No unsafe CF records found at {unsafe_path}")
        print("       Run generate_unsafe_cf.py first.")

    print(f"Generating figures → {figures_dir}")

    if unsafe_records:
        plot_divergence_histogram(unsafe_records, figures_dir)
        plot_action_distribution(unsafe_records, figures_dir)
        plot_cf_per_chunk(unsafe_records, figures_dir)

    if unsafe_action_outputs:
        plot_trajectory_sample_grid(unsafe_action_outputs, figures_dir, n_samples=n_samples)

    if safe_records or unsafe_records:
        plot_safe_vs_unsafe_comparison(safe_records, unsafe_records, figures_dir)


def main():
    parser = argparse.ArgumentParser(description="Generate CF visualisation figures.")
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    parser.add_argument("--n-samples", type=int, default=8, help="Trajectory samples in grid (default: 8)")
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    visualize_cf(config, n_samples=args.n_samples)


if __name__ == "__main__":
    main()
