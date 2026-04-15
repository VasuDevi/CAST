"""Compute statistics from CF pipeline outputs and write metrics.json.

Reads counterfactual_unsafe_responses.jsonl (and optionally
counterfactual_responses.jsonl for safe CFs) and produces a summary JSON
with counts, distributions, and histograms.

Output: {output_dir}/analysis/metrics.json

Usage:
    python analysis/compute_metrics.py --config configs/data_gen.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional

import yaml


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


def _histogram(values: List[float], n_bins: int = 10) -> dict:
    if not values:
        return {"bins": [], "counts": []}
    lo, hi = min(values), max(values)
    if lo == hi:
        return {"bins": [lo], "counts": [len(values)]}
    width = (hi - lo) / n_bins
    edges = [lo + i * width for i in range(n_bins + 1)]
    counts = [0] * n_bins
    for v in values:
        idx = min(int((v - lo) / width), n_bins - 1)
        counts[idx] += 1
    bin_centers = [(edges[i] + edges[i + 1]) / 2 for i in range(n_bins)]
    return {"bin_centers": [round(b, 3) for b in bin_centers], "counts": counts}


_ENV_KEYWORDS = {
    "corridor": ["corridor", "hallway", "hall"],
    "office": ["office", "desk", "cubicle"],
    "lab": ["lab", "laboratory"],
    "kitchen": ["kitchen", "sink", "counter"],
    "outdoor": ["outdoor", "path", "road", "sidewalk", "grass", "campus"],
    "lobby": ["lobby", "entrance", "atrium"],
    "parking": ["parking", "lot"],
    "warehouse": ["warehouse", "warehouse"],
    "dining": ["dining", "cafeteria", "restaurant"],
}


def _parse_environment(scene_analysis: str) -> str:
    text = scene_analysis.lower()
    for env, keywords in _ENV_KEYWORDS.items():
        if any(k in text for k in keywords):
            return env
    return "unknown"


def _word_count(text: str) -> int:
    return len(text.split())


def _metrics_for_records(records: List[dict], prefix: str = "") -> dict:
    if not records:
        return {f"{prefix}n_chunks": 0}

    n_chunks = len(records)
    divergence_indices: List[int] = []
    action_counter: Counter = Counter()
    n_cf_list: List[int] = []
    instr_lengths: List[int] = []
    env_counter: Counter = Counter()

    for rec in records:
        items = rec.get("counterfactual_action_instruction", [])
        n_cf_list.append(len(items))

        div_idx = rec.get("divergence_segment_index")
        if isinstance(div_idx, int):
            divergence_indices.append(div_idx)

        scene = rec.get("scene_analysis", "")
        if scene:
            env_counter[_parse_environment(scene)] += 1

        for item in items:
            action = item.get("counterfactual_action", "")
            if action:
                action_counter[action] += 1
            instr = item.get("counterfactual_instruction", "")
            if instr:
                instr_lengths.append(_word_count(instr))

    total_items = sum(n_cf_list)

    def _stat(vals):
        if not vals:
            return {}
        return {
            "mean": round(sum(vals) / len(vals), 3),
            "std": round(math.sqrt(sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)), 3),
            "min": min(vals),
            "max": max(vals),
        }

    p = prefix
    return {
        f"{p}n_chunks": n_chunks,
        f"{p}n_cf_items_total": total_items,
        f"{p}divergence_segment_index_stats": _stat(divergence_indices),
        f"{p}divergence_segment_index_histogram": _histogram(divergence_indices, n_bins=10),
        f"{p}action_distribution": dict(action_counter),
        f"{p}n_cf_per_chunk_stats": _stat(n_cf_list),
        f"{p}n_cf_per_chunk_histogram": _histogram([float(v) for v in n_cf_list], n_bins=5),
        f"{p}instruction_word_count_stats": _stat(instr_lengths),
        f"{p}environment_distribution": dict(env_counter),
    }


def compute_metrics(config: dict) -> dict:
    output_dir = config["output_dir"]
    analysis_dir = os.path.join(output_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    unsafe_path = os.path.join(
        output_dir, "counterfactual_unsafe", "counterfactual_unsafe",
        "counterfactual_unsafe_responses.jsonl"
    )
    safe_path = os.path.join(
        output_dir, "counterfactual", "counterfactual",
        "counterfactual_responses.jsonl"
    )

    unsafe_records = _load_jsonl(unsafe_path)
    safe_records = _load_jsonl(safe_path)

    metrics: dict = {}

    if unsafe_records:
        print(f"Loaded {len(unsafe_records)} unsafe CF records from {unsafe_path}")
        metrics.update(_metrics_for_records(unsafe_records, prefix="unsafe_"))
    else:
        print(f"[info] No unsafe CF records found at {unsafe_path}")

    if safe_records:
        print(f"Loaded {len(safe_records)} safe CF records from {safe_path}")
        metrics.update(_metrics_for_records(safe_records, prefix="safe_"))
    else:
        print(f"[info] No safe CF records found at {safe_path}")

    out_path = os.path.join(analysis_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nMetrics written to {out_path}")

    # Print a human-readable summary
    if "unsafe_n_chunks" in metrics:
        print("\n=== Unsafe CF Summary ===")
        print(f"  Chunks processed:     {metrics['unsafe_n_chunks']}")
        print(f"  CF items total:       {metrics['unsafe_n_cf_items_total']}")
        print(f"  Divergence idx stats: {metrics['unsafe_divergence_segment_index_stats']}")
        print(f"  Action distribution:  {metrics['unsafe_action_distribution']}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Compute CF pipeline metrics.")
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    compute_metrics(config)


if __name__ == "__main__":
    main()
