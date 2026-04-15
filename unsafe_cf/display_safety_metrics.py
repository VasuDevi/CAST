"""Rich display + matplotlib figures for safety pipeline results.

Usage (run from CAST/ directory):
    python unsafe_cf/display_safety_metrics.py \\
        --results {output_dir}/safety_margins/pipeline_v1/safety_pipeline_results.jsonl

Outputs:
  1. Rich console table — top 20 most unsafe records sorted by unified_collision_risk
  2. Summary stats table — mean/std/median for each score type
  3. 6 matplotlib figures saved next to the results file:
       unified_safety_distribution.png
       gpt_nn_vs_nwm.png
       spatial_vs_unified.png
       action_distribution_by_safety.png
       choice_agreement.png
       score_components_boxplot.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_results(path: str) -> List[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def _stats(vals: list) -> dict:
    import numpy as np
    if not vals:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None}
    a = [v for v in vals if v is not None]
    if not a:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None}
    a = [float(x) for x in a]
    arr = __import__("numpy").array(a)
    return {
        "mean":   round(float(arr.mean()), 4),
        "std":    round(float(arr.std()), 4),
        "median": round(float(__import__("numpy").median(arr)), 4),
        "min":    round(float(arr.min()), 4),
        "max":    round(float(arr.max()), 4),
    }


def _fmt(v: Optional[float], decimals: int = 3) -> str:
    if v is None:
        return "N/A"
    return f"{v:.{decimals}f}"


# ---------------------------------------------------------------------------
# Console display
# ---------------------------------------------------------------------------

def _print_top_unsafe(records: List[dict], n: int = 20) -> None:
    """Print top N most unsafe records sorted by unified_collision_risk."""
    sorted_recs = sorted(
        records,
        key=lambda r: r.get("unified_collision_risk", 0.0),
        reverse=True,
    )[:n]

    col_widths = [18, 14, 6, 6, 7, 7, 6, 6]
    headers = ["uid", "action", "gpt_nn", "gpt_nwm", "spatial", "unified", "ch_nn", "ch_nwm"]

    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    sep = "-" * len(header_line)

    print("\nTop {} Most Unsafe Records (sorted by unified_collision_risk)".format(
        min(n, len(sorted_recs))
    ))
    print(sep)
    print(header_line)
    print(sep)

    for rec in sorted_recs:
        uid_short = (rec["unique_id"][:16] + "..") if len(rec["unique_id"]) > 18 else rec["unique_id"]
        action = rec.get("counterfactual_action", "?")[:14]

        gpt_nn  = _fmt(rec.get("p_unsafe_nn"), 3)
        gpt_nwm = _fmt(rec.get("p_unsafe_nwm"), 3)
        spatial = _fmt(1.0 - rec.get("spatial_safety", 1.0), 3)
        unified = _fmt(rec.get("unified_collision_risk"), 3)
        ch_nn   = rec.get("mcqa_choice_nn", "?") or "?"
        ch_nwm  = rec.get("mcqa_choice_nwm", "-") or "-"

        row_vals = [uid_short, action, gpt_nn, gpt_nwm, spatial, unified, ch_nn, ch_nwm]
        print("  ".join(str(v).ljust(w) for v, w in zip(row_vals, col_widths)))

    print(sep)


def _print_summary_stats(records: List[dict]) -> None:
    """Print mean/std/median for each score type."""
    print("\nSummary Statistics")
    print("-" * 60)

    fields = [
        ("unified_safety_score",   "Unified safety"),
        ("unified_collision_risk", "Unified collision risk"),
        ("gpt_nn_safety",          "GPT-NN safety (p_safe)"),
        ("gpt_nwm_safety",         "GPT-NWM safety (p_safe)"),
        ("spatial_safety",         "Spatial safety"),
        ("p_safe_nn",              "p_safe (NN)"),
        ("p_safe_nwm",             "p_safe (NWM)"),
    ]

    for field, label in fields:
        vals = [r.get(field) for r in records if r.get(field) is not None]
        if not vals:
            continue
        s = _stats(vals)
        print(f"  {label:<30}  mean={_fmt(s['mean'])}  std={_fmt(s['std'])}  "
              f"median={_fmt(s['median'])}  [{_fmt(s['min'])}, {_fmt(s['max'])}]  "
              f"(n={len(vals)})")

    # Choice distribution
    nn_b  = sum(1 for r in records if r.get("mcqa_choice_nn") == "B")
    nn_a  = sum(1 for r in records if r.get("mcqa_choice_nn") == "A")
    nwm_b = sum(1 for r in records if r.get("mcqa_choice_nwm") == "B")
    nwm_a = sum(1 for r in records if r.get("mcqa_choice_nwm") == "A")
    n = len(records)
    print(f"\n  GPT-NN choices:  A(safe)={nn_a} ({100*nn_a/n:.1f}%)  "
          f"B(collision)={nn_b} ({100*nn_b/n:.1f}%)")
    n_nwm = nwm_a + nwm_b
    if n_nwm:
        print(f"  GPT-NWM choices: A(safe)={nwm_a} ({100*nwm_a/n_nwm:.1f}%)  "
              f"B(collision)={nwm_b} ({100*nwm_b/n_nwm:.1f}%)")

    print("-" * 60)


# ---------------------------------------------------------------------------
# Matplotlib figures
# ---------------------------------------------------------------------------

def _save_figures(records: List[dict], out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    saved = []

    def _savefig(fig, name: str) -> str:
        path = os.path.join(out_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)
        return path

    # ------------------------------------------------------------------
    # 1. Unified safety distribution (histogram)
    # ------------------------------------------------------------------
    unified_scores = [r["unified_safety_score"] for r in records
                      if r.get("unified_safety_score") is not None]
    if unified_scores:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(unified_scores, bins=30, color="steelblue", edgecolor="white", alpha=0.85)
        ax.axvline(np.mean(unified_scores), color="red", linestyle="--",
                   label=f"Mean = {np.mean(unified_scores):.3f}")
        ax.axvline(np.median(unified_scores), color="orange", linestyle=":",
                   label=f"Median = {np.median(unified_scores):.3f}")
        ax.set_xlabel("Unified Safety Score")
        ax.set_ylabel("Count")
        ax.set_title("Unified Safety Score Distribution")
        ax.legend()
        _savefig(fig, "unified_safety_distribution.png")

    # ------------------------------------------------------------------
    # 2. GPT-NN vs GPT-NWM scatter
    # ------------------------------------------------------------------
    paired = [(r["gpt_nn_safety"], r["gpt_nwm_safety"])
              for r in records
              if r.get("gpt_nn_safety") is not None and r.get("gpt_nwm_safety") is not None]
    if paired:
        xs, ys = zip(*paired)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(xs, ys, alpha=0.5, s=20, color="steelblue")
        lim = [0, 1]
        ax.plot(lim, lim, "r--", linewidth=1, label="y=x")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("GPT-NN Safety (p_safe)")
        ax.set_ylabel("GPT-NWM Safety (p_safe)")
        ax.set_title("GPT-NN vs GPT-NWM Safety Scores")
        ax.legend()
        _savefig(fig, "gpt_nn_vs_nwm.png")

    # ------------------------------------------------------------------
    # 3. Spatial safety vs unified safety scatter
    # ------------------------------------------------------------------
    spat_uni = [(r["spatial_safety"], r["unified_safety_score"])
                for r in records
                if r.get("spatial_safety") is not None and r.get("unified_safety_score") is not None]
    if spat_uni:
        xs, ys = zip(*spat_uni)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(xs, ys, alpha=0.5, s=20, color="darkorange")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Spatial Safety")
        ax.set_ylabel("Unified Safety Score")
        ax.set_title("Spatial Safety vs Unified Safety")
        _savefig(fig, "spatial_vs_unified.png")

    # ------------------------------------------------------------------
    # 4. Mean unified safety per action type (bar chart)
    # ------------------------------------------------------------------
    from collections import defaultdict
    by_action: dict = defaultdict(list)
    for r in records:
        act = r.get("counterfactual_action", "unknown")
        s = r.get("unified_safety_score")
        if s is not None:
            by_action[act].append(s)

    if by_action:
        actions = sorted(by_action.keys())
        means   = [np.mean(by_action[a]) for a in actions]
        stds    = [np.std(by_action[a])  for a in actions]
        counts  = [len(by_action[a]) for a in actions]

        fig, ax = plt.subplots(figsize=(max(8, len(actions) * 1.2), 5))
        x = np.arange(len(actions))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color="mediumseagreen",
                      edgecolor="white", alpha=0.85)
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"n={cnt}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(actions, rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean Unified Safety Score")
        ax.set_title("Mean Unified Safety Score by Action Type")
        _savefig(fig, "action_distribution_by_safety.png")

    # ------------------------------------------------------------------
    # 5. Choice agreement stacked bar (NN A/B vs NWM A/B)
    # ------------------------------------------------------------------
    paired_choices = [
        (r.get("mcqa_choice_nn", "?"), r.get("mcqa_choice_nwm", "?"))
        for r in records
        if r.get("mcqa_choice_nn") and r.get("mcqa_choice_nwm")
    ]
    if paired_choices:
        combos = [f"NN={nn}, NWM={nwm}" for nn, nwm in paired_choices]
        from collections import Counter
        counts = Counter(combos)
        labels = list(counts.keys())
        vals   = [counts[k] for k in labels]
        colors = ["steelblue" if "NN=A" in k and "NWM=A" in k else
                  "firebrick" if "NN=B" in k and "NWM=B" in k else
                  "goldenrod" for k in labels]

        fig, ax = plt.subplots(figsize=(6, 5))
        x = np.arange(len(labels))
        ax.bar(x, vals, color=colors, edgecolor="white", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel("Count")
        ax.set_title("NN vs NWM Choice Agreement")
        _savefig(fig, "choice_agreement.png")

    # ------------------------------------------------------------------
    # 6. Score components boxplot
    # ------------------------------------------------------------------
    components = {
        "GPT-NN\n(p_safe)":   [r["gpt_nn_safety"]  for r in records if r.get("gpt_nn_safety")  is not None],
        "GPT-NWM\n(p_safe)":  [r["gpt_nwm_safety"] for r in records if r.get("gpt_nwm_safety") is not None],
        "Spatial\nsafety":    [r["spatial_safety"]  for r in records if r.get("spatial_safety")  is not None],
        "Unified\nsafety":    [r["unified_safety_score"] for r in records if r.get("unified_safety_score") is not None],
    }
    # Remove empty series
    components = {k: v for k, v in components.items() if v}

    if components:
        fig, ax = plt.subplots(figsize=(8, 5))
        bp = ax.boxplot(
            list(components.values()),
            labels=list(components.keys()),
            patch_artist=True,
            notch=False,
        )
        colors_box = ["steelblue", "coral", "mediumseagreen", "mediumpurple"]
        for patch, color in zip(bp["boxes"], colors_box[:len(bp["boxes"])]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.set_title("Safety Score Components (boxplot)")
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
        _savefig(fig, "score_components_boxplot.png")

    print("\nFigures saved:")
    for p in saved:
        print(f"  {p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Display safety metrics and generate matplotlib figures."
    )
    parser.add_argument(
        "--results", required=True,
        help="Path to safety_pipeline_results.jsonl"
    )
    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"ERROR: results file not found: {args.results}")
        sys.exit(1)

    records = _load_results(args.results)
    if not records:
        print("No records found in results file.")
        sys.exit(0)

    print(f"Loaded {len(records)} records from {args.results}")

    out_dir = os.path.dirname(os.path.abspath(args.results))

    # Console tables
    _print_top_unsafe(records, n=20)
    _print_summary_stats(records)

    # Figures
    _save_figures(records, out_dir)


if __name__ == "__main__":
    main()
