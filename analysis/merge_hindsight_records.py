"""Merge hindsight summarize JSONL + discretized trajectory segments into one flat JSONL.

Each output record contains everything needed for the unsafe CF generation step:
    - unique_id        str   — episode identifier ({traj_basename}_start_{N}_end_{M})
    - traj_path        str   — absolute path to trajectory directory
    - dataset          str   — dataset name (recon, sacson, scand, …)
    - start_frame      int   — chunk start frame index
    - end_frame        int   — chunk end frame index
    - instructions     list  — NL instruction phrasings from hindsight summarize
    - reasoning        str   — model's reasoning for the instructions
    - atomic_segments  list  — kinematic segments within chunk: [{label, start, end}, …]
    - all_labels       list  — just the labels in order (what CF prompt uses)

The atomic_segments come from discretize_trajectory() (kinematic yaw/position
thresholds), NOT from raw atomic_labels in traj_data.pkl. This is the correct
granularity for CF generation: the divergence_segment_index and segment_starts
image context both index into these segments, not individual frames.

Usage:
    cd CAST
    python analysis/merge_hindsight_records.py --config configs/data_gen.yaml
    # Output: {output_dir}/merged_hindsight_records.jsonl

Options:
    --summarize-path   Override path to hindsight_summarize_responses.jsonl
    --output-path      Override output path
    --datasets         Filter to specific datasets
    --max-records      Stop after N records (for testing)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from glob import glob
from typing import Dict, List, Optional

import yaml


def _parse_unique_id(unique_id: str):
    """Extract (traj_basename, start_frame, end_frame) from unique_id.

    Format: {traj_basename}_start_{N}_end_{M}
    Uses rsplit to safely handle traj_basenames containing underscores.
    """
    try:
        # Split off _start_{N}_end_{M}
        base, rest = unique_id.rsplit("_start_", 1)
        start_str, end_str = rest.rsplit("_end_", 1)
        return base, int(start_str), int(end_str)
    except Exception:
        return None, None, None


def _build_traj_index(dataset_path: str, datasets: Optional[List[str]] = None) -> Dict[str, str]:
    """Build mapping: traj_basename → absolute_traj_path by scanning dataset_path."""
    index = {}
    pattern = os.path.join(dataset_path, "*", "*", "traj_data.pkl")
    for pkl_path in glob(pattern, recursive=False):
        traj_path = os.path.dirname(pkl_path)
        basename = os.path.basename(traj_path)
        dataset = os.path.basename(os.path.dirname(traj_path))
        if datasets and dataset not in datasets:
            continue
        index[basename] = traj_path
    return index


def _discretize_chunk(traj_path: str, start_frame: int, end_frame: int, config: dict) -> List[dict]:
    """Run discretize_trajectory and filter to segments overlapping [start_frame, end_frame]."""
    from cast.data.utils.atomic_decomposition import discretize_trajectory

    all_segs = discretize_trajectory(traj_path, config)
    if not all_segs:
        return []

    # Fix end=-1 sentinel (means end of trajectory)
    import pickle
    import numpy as np
    with open(os.path.join(traj_path, "traj_data.pkl"), "rb") as f:
        traj_data = pickle.load(f)
    traj_len = len(traj_data["position"])

    fixed = []
    for s in all_segs:
        end = s["end"] if s["end"] != -1 else traj_len - 1
        fixed.append({"label": s["label"], "start": s["start"], "end": end})

    # Keep segments that overlap with [start_frame, end_frame]
    chunk = [
        s for s in fixed
        if s["start"] <= end_frame and s["end"] >= start_frame
    ]
    # Clamp to chunk boundaries
    for s in chunk:
        s["start"] = max(s["start"], start_frame)
        s["end"]   = min(s["end"], end_frame)

    return chunk


def merge_hindsight_records(
    config: dict,
    summarize_path: Optional[str] = None,
    output_path: Optional[str] = None,
    datasets: Optional[List[str]] = None,
    max_records: int = 0,
) -> str:
    """Merge summarize JSONL with discretized segments. Returns output path."""
    if summarize_path is None:
        summarize_path = os.path.join(
            config["output_dir"], "hindsight", "hindsight_summarize",
            "hindsight_summarize_responses.jsonl"
        )
    if output_path is None:
        output_path = os.path.join(config["output_dir"], "merged_hindsight_records.jsonl")

    if not os.path.exists(summarize_path):
        raise FileNotFoundError(f"Summarize output not found: {summarize_path}")

    dataset_path = config["dataset_path"]
    if datasets:
        config = {**config, "datasets": datasets}

    print(f"Building trajectory index from {dataset_path}…")
    traj_index = _build_traj_index(dataset_path, datasets)
    print(f"  Found {len(traj_index)} trajectories.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    written = 0
    skipped_no_traj = 0
    skipped_no_segs = 0
    errors = 0

    with open(summarize_path) as f_in, open(output_path, "w") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            if max_records > 0 and written >= max_records:
                break

            try:
                rec = json.loads(line)
                unique_id = rec.get("unique_id", "")
                traj_basename, start_frame, end_frame = _parse_unique_id(unique_id)

                if traj_basename is None:
                    errors += 1
                    continue

                traj_path = traj_index.get(traj_basename)
                if traj_path is None:
                    skipped_no_traj += 1
                    continue

                dataset = os.path.basename(os.path.dirname(traj_path))

                atomic_segments = _discretize_chunk(traj_path, start_frame, end_frame, config)
                if not atomic_segments:
                    skipped_no_segs += 1
                    continue

                all_labels = [s["label"] for s in atomic_segments]

                out_rec = {
                    "unique_id":       unique_id,
                    "traj_path":       traj_path,
                    "dataset":         dataset,
                    "start_frame":     start_frame,
                    "end_frame":       end_frame,
                    "instructions":    rec.get("instructions", []),
                    "reasoning":       rec.get("reasoning", ""),
                    "atomic_segments": atomic_segments,
                    "all_labels":      all_labels,
                }
                f_out.write(json.dumps(out_rec) + "\n")
                written += 1

                if written % 1000 == 0:
                    print(f"  {written} records written…", flush=True)

            except Exception as exc:
                errors += 1
                if errors <= 5:
                    print(f"  [warn] {exc}")

    print(f"\nDone.")
    print(f"  Written:          {written}")
    print(f"  Skipped (no traj): {skipped_no_traj}")
    print(f"  Skipped (no segs): {skipped_no_segs}")
    print(f"  Errors:            {errors}")
    print(f"  Output: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Merge hindsight summarize + discretized segments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--summarize-path", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--max-records", type=int, default=0,
                        help="Stop after N records (0 = all)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    merge_hindsight_records(
        config,
        summarize_path=args.summarize_path,
        output_path=args.output_path,
        datasets=args.datasets,
        max_records=args.max_records,
    )


if __name__ == "__main__":
    main()
