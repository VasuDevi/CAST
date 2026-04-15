"""One-shot analysis runner: serialize → compute_metrics → visualize.

Usage:
    python analysis/run_analysis.py --config configs/data_gen.yaml
    python analysis/run_analysis.py --config configs/data_gen.yaml --n-samples 8
    python analysis/run_analysis.py --config configs/data_gen.yaml --skip-serialize
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml


def main():
    parser = argparse.ArgumentParser(description="Run full CF analysis pipeline.")
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    parser.add_argument("--n-samples", type=int, default=8, help="Trajectory samples in grid")
    parser.add_argument("--skip-serialize", action="store_true", help="Skip PKL → JSONL step")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    output_dir = config["output_dir"]
    print("=" * 70)
    print("CAST Analysis Pipeline")
    print(f"  output_dir: {output_dir}")
    print("=" * 70)

    if not args.skip_serialize:
        print("\n[1/3] Serializing PKL outputs to JSONL…")
        from analysis.serialize_outputs import serialize_outputs
        serialize_outputs(config, safe=True, unsafe=True)
    else:
        print("\n[1/3] Skipping serialization (--skip-serialize)")

    print("\n[2/3] Computing metrics…")
    from analysis.compute_metrics import compute_metrics
    metrics = compute_metrics(config)

    print("\n[3/3] Generating figures…")
    from analysis.visualize_cf import visualize_cf
    visualize_cf(config, n_samples=args.n_samples)

    print("\n" + "=" * 70)
    print("Analysis complete. Outputs:")
    print(f"  Metrics:  {output_dir}/analysis/metrics.json")
    print(f"  Figures:  {output_dir}/analysis/figures/")
    print(f"  JSONL:    {output_dir}/unsafe_action_generation/unsafe_action_generation_outputs.jsonl")
    print("=" * 70)


if __name__ == "__main__":
    main()
