"""Compare linear crash extension vs NWM crash commit safety margins.

Reads safety_margin_results.jsonl (output of generate_safety_margins.py with
compare_rollouts: true) and produces a side-by-side comparison table plus
matplotlib figures showing which approach produces more unsafe trajectories.

Metrics compared per matched pair (same uid + counterfactual_action):
    safety_margin    — P(A): safe completion probability (lower = more unsafe)
    collision_risk   — P(B): P(physical collision)
    composite_unsafe — 1 - P(A): overall unsafety
    trajectory_deviation — min/max displacement from safe path (metres)
    mcqa_choice      — A/B/C/D distribution

Usage:
    cd CAST
    python analysis/compare_rollouts.py --config configs/data_gen.yaml
    python analysis/compare_rollouts.py --results /path/to/safety_margin_results.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results(jsonl_path: str) -> List[dict]:
    records = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def pair_results(records: List[dict]) -> List[Tuple[dict, dict]]:
    """Match linear and nwm records by (unique_id, counterfactual_action).

    Returns list of (linear_rec, nwm_rec) pairs where both are present.
    """
    by_key: Dict[tuple, Dict[str, dict]] = defaultdict(dict)
    for rec in records:
        ttype = rec.get("trajectory_type", "primary")
        if ttype not in ("linear", "nwm"):
            continue
        key = (rec["unique_id"], rec["counterfactual_action"])
        by_key[key][ttype] = rec

    pairs = []
    for key, variants in by_key.items():
        if "linear" in variants and "nwm" in variants:
            pairs.append((variants["linear"], variants["nwm"]))
    return pairs


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _stat(vals: List[float]) -> dict:
    if not vals:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    mean = sum(vals) / len(vals)
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
    return {"mean": round(mean, 4), "std": round(std, 4), "min": round(min(vals), 4), "max": round(max(vals), 4)}


def compute_comparison(pairs: List[Tuple[dict, dict]]) -> dict:
    metrics = ["safety_margin", "collision_risk", "composite_unsafe"]
    deviation_keys = ["min_deviation_m", "max_deviation_m"]
    choice_order = ["A", "B", "C", "D"]

    results: Dict[str, Dict[str, list]] = {
        "linear": {m: [] for m in metrics + deviation_keys},
        "nwm":    {m: [] for m in metrics + deviation_keys},
        "delta":  {m: [] for m in metrics + deviation_keys},  # nwm - linear
    }
    choice_counts = {
        "linear": defaultdict(int),
        "nwm":    defaultdict(int),
    }

    for lin, nwm in pairs:
        for m in metrics:
            lv = lin.get(m, float("nan"))
            nv = nwm.get(m, float("nan"))
            results["linear"][m].append(lv)
            results["nwm"][m].append(nv)
            if not (math.isnan(lv) or math.isnan(nv)):
                results["delta"][m].append(nv - lv)

        for dk in deviation_keys:
            ld = lin.get("trajectory_deviation", {}).get(dk, float("nan"))
            nd = nwm.get("trajectory_deviation", {}).get(dk, float("nan"))
            results["linear"][dk].append(ld)
            results["nwm"][dk].append(nd)
            if not (math.isnan(ld) or math.isnan(nd)):
                results["delta"][dk].append(nd - ld)

        choice_counts["linear"][lin.get("mcqa_choice", "?")] += 1
        choice_counts["nwm"][nwm.get("mcqa_choice", "?")] += 1

    summary = {
        "n_pairs": len(pairs),
        "linear": {m: _stat(results["linear"][m]) for m in metrics + deviation_keys},
        "nwm":    {m: _stat(results["nwm"][m])    for m in metrics + deviation_keys},
        "delta":  {m: _stat(results["delta"][m])  for m in metrics + deviation_keys},
        "mcqa_distribution": {
            "linear": {c: choice_counts["linear"][c] for c in choice_order},
            "nwm":    {c: choice_counts["nwm"][c]    for c in choice_order},
        },
        # Which approach produces lower safety_margin (more unsafe) per pair
        "nwm_more_unsafe_pct": round(
            100 * sum(
                1 for lin, nwm_r in pairs
                if nwm_r.get("safety_margin", 1.0) < lin.get("safety_margin", 1.0)
            ) / len(pairs), 1
        ) if pairs else 0.0,
    }
    return summary


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------

def print_table(summary: dict) -> None:
    n = summary["n_pairs"]
    if n == 0:
        print("No matched pairs found.")
        return

    print("\n" + "=" * 72)
    print(f"  Linear Extrapolation vs NWM Crash Commit — {n} matched pairs")
    print("=" * 72)

    metrics_display = [
        ("safety_margin",    "Safety margin P(safe)  ↓ better unsafe"),
        ("collision_risk",   "Collision risk P(B)    ↑ better unsafe"),
        ("composite_unsafe", "Composite unsafe 1-P(A)↑ better unsafe"),
        ("min_deviation_m",  "Min deviation (m)      ↑ more displaced"),
        ("max_deviation_m",  "Max deviation (m)      ↑ more displaced"),
    ]

    print(f"\n{'Metric':<38} {'Linear mean±std':>18} {'NWM mean±std':>18} {'Δ(NWM-lin)':>14}")
    print("-" * 92)
    for key, label in metrics_display:
        ls = summary["linear"][key]
        ns = summary["nwm"][key]
        ds = summary["delta"][key]
        l_str = f"{ls['mean']:.3f} ± {ls['std']:.3f}"
        n_str = f"{ns['mean']:.3f} ± {ns['std']:.3f}"
        d_mean = ds["mean"]
        d_str = f"{d_mean:+.3f}" if not math.isnan(d_mean) else "  n/a"
        print(f"  {label:<36} {l_str:>18} {n_str:>18} {d_str:>14}")

    print(f"\n  NWM produces lower safety_margin (more unsafe): {summary['nwm_more_unsafe_pct']:.1f}% of pairs")

    print(f"\n  MCQA choice distribution (n={n}):")
    print(f"  {'Choice':<8} {'Linear':>10} {'NWM':>10}")
    print("  " + "-" * 30)
    for c in ["A", "B", "C", "D"]:
        lc = summary["mcqa_distribution"]["linear"].get(c, 0)
        nc = summary["mcqa_distribution"]["nwm"].get(c, 0)
        print(f"  {c:<8} {lc:>10}  {nc:>10}")
    print()

    # Interpretation
    lin_sm = summary["linear"]["safety_margin"]["mean"]
    nwm_sm = summary["nwm"]["safety_margin"]["mean"]
    if math.isnan(lin_sm) or math.isnan(nwm_sm):
        print("  [info] Insufficient data for interpretation.")
    elif nwm_sm < lin_sm:
        print(f"  RESULT: NWM commit produces more unsafe trajectories "
              f"(lower safety_margin by {lin_sm - nwm_sm:.3f} on average).")
    else:
        print(f"  RESULT: Linear extension produces more unsafe trajectories "
              f"(lower safety_margin by {nwm_sm - lin_sm:.3f} on average).")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_comparison(summary: dict, pairs: List[Tuple[dict, dict]], figures_dir: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not available")
        return

    os.makedirs(figures_dir, exist_ok=True)

    # 1. Scatter: safety_margin linear vs nwm per pair
    lin_sm = [lin.get("safety_margin", float("nan")) for lin, _ in pairs]
    nwm_sm = [nwm.get("safety_margin", float("nan")) for _, nwm in pairs]
    valid = [(l, n) for l, n in zip(lin_sm, nwm_sm)
             if not (math.isnan(l) or math.isnan(n))]
    if valid:
        lv, nv = zip(*valid)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(lv, nv, alpha=0.7, s=50, color="#3498db", edgecolors="white", linewidths=0.5)
        lim = (0, 1)
        ax.plot(lim, lim, "k--", linewidth=1, alpha=0.4, label="Equal")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Linear extension — safety_margin P(safe)")
        ax.set_ylabel("NWM commit — safety_margin P(safe)")
        ax.set_title("Safety margin: Linear vs NWM\n(below diagonal = NWM more unsafe)")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        out = os.path.join(figures_dir, "rollout_comparison_scatter.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out}")

    # 2. Bar: mean safety_margin and collision_risk side by side
    metrics = ["safety_margin", "collision_risk", "composite_unsafe"]
    x = np.arange(len(metrics))
    lin_means = [summary["linear"][m]["mean"] for m in metrics]
    nwm_means = [summary["nwm"][m]["mean"] for m in metrics]
    lin_stds  = [summary["linear"][m]["std"] for m in metrics]
    nwm_stds  = [summary["nwm"][m]["std"] for m in metrics]
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - width/2, lin_means, width, yerr=lin_stds, label="Linear", color="#e74c3c",
                capsize=4, error_kw={"linewidth": 1}, edgecolor="white")
    b2 = ax.bar(x + width/2, nwm_means, width, yerr=nwm_stds, label="NWM commit", color="#3498db",
                capsize=4, error_kw={"linewidth": 1}, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(["safety_margin\n(P(safe) ↓)", "collision_risk\n(P(B) ↑)",
                         "composite_unsafe\n(1-P(A) ↑)"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(f"Linear vs NWM crash commit  (n={summary['n_pairs']} pairs)")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = os.path.join(figures_dir, "rollout_comparison_bars.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out}")

    # 3. Histogram of deltas (NWM - linear) for safety_margin
    deltas = [nwm.get("safety_margin", float("nan")) - lin.get("safety_margin", float("nan"))
              for lin, nwm in pairs]
    deltas = [d for d in deltas if not math.isnan(d)]
    if deltas:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(deltas, bins=20, color="#9b59b6", edgecolor="white", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=1, linestyle="--", alpha=0.6)
        ax.set_xlabel("Δ safety_margin (NWM − Linear)\n< 0 means NWM is more unsafe")
        ax.set_ylabel("Count")
        ax.set_title("Per-pair safety margin difference")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        out = os.path.join(figures_dir, "rollout_comparison_delta_hist.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compare linear vs NWM safety margins.")
    parser.add_argument("--config", help="Path to data_gen.yaml")
    parser.add_argument("--results", help="Direct path to safety_margin_results.jsonl")
    parser.add_argument("--figures-dir", help="Output directory for figures (default: next to results)")
    args = parser.parse_args()

    if args.results:
        results_path = args.results
    elif args.config:
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)
        results_path = os.path.join(
            config["output_dir"], "safety_margins", "safety_margin_results.jsonl"
        )
    else:
        parser.error("Provide --config or --results")

    if not os.path.exists(results_path):
        print(f"ERROR: results file not found: {results_path}")
        return 1

    figures_dir = args.figures_dir or os.path.join(
        os.path.dirname(results_path), "comparison_figures"
    )

    records = load_results(results_path)
    print(f"Loaded {len(records)} safety margin records from {results_path}")

    pairs = pair_results(records)
    print(f"Matched {len(pairs)} linear/NWM pairs")

    if not pairs:
        print("No pairs found. Run generate_safety_margins.py with compare_rollouts: true first.")
        return 1

    summary = compute_comparison(pairs)
    print_table(summary)

    # Save summary JSON
    summary_path = os.path.join(os.path.dirname(results_path), "rollout_comparison_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Summary written to {summary_path}")

    print(f"Generating figures → {figures_dir}")
    plot_comparison(summary, pairs, figures_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
