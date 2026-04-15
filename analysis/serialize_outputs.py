"""Serialize PKL pipeline outputs to JSONL for easy loading.

Converts action_generation_outputs.pkl and unsafe_action_generation_outputs.pkl
(which contain numpy arrays keyed by traj_path) to newline-delimited JSON files
where numpy arrays are serialized as lists.

The resulting JSONL files can be loaded with:
    import json
    records = [json.loads(l) for l in open("...outputs.jsonl")]

Or with HuggingFace datasets (no extra dep required to run this script):
    from datasets import load_dataset
    ds = load_dataset("json", data_files="...outputs.jsonl", split="train")

Usage (run from CAST/ directory):
    python analysis/serialize_outputs.py --config configs/data_gen.yaml
    python analysis/serialize_outputs.py --config configs/data_gen.yaml --safe
    python analysis/serialize_outputs.py --config configs/data_gen.yaml --unsafe
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import yaml


def _numpy_to_json(obj):
    """Recursively convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _numpy_to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_numpy_to_json(v) for v in obj]
    return obj


def _serialize_action_outputs(pkl_path: str, jsonl_path: str) -> int:
    """Convert action_generation_outputs.pkl → JSONL. Returns record count."""
    if not os.path.exists(pkl_path):
        print(f"  [skip] not found: {pkl_path}")
        return 0

    with open(pkl_path, "rb") as f:
        outputs_by_traj = pickle.load(f)  # dict: traj_path → list[dict]

    count = 0
    with open(jsonl_path, "w") as out:
        for traj_path, records in outputs_by_traj.items():
            for rec in records:
                row = _numpy_to_json(dict(rec))
                out.write(json.dumps(row) + "\n")
                count += 1

    print(f"  Wrote {count} records → {jsonl_path}")
    return count


def serialize_outputs(config: dict, safe: bool = True, unsafe: bool = True) -> None:
    output_dir = config["output_dir"]

    if safe:
        pkl_path = os.path.join(output_dir, "action_generation", "action_generation_outputs.pkl")
        jsonl_path = os.path.join(output_dir, "action_generation", "action_generation_outputs.jsonl")
        _serialize_action_outputs(pkl_path, jsonl_path)

    if unsafe:
        pkl_path = os.path.join(output_dir, "unsafe_action_generation", "unsafe_action_generation_outputs.pkl")
        jsonl_path = os.path.join(output_dir, "unsafe_action_generation", "unsafe_action_generation_outputs.jsonl")
        _serialize_action_outputs(pkl_path, jsonl_path)

    print("\nTo load with HuggingFace datasets:")
    print("  from datasets import load_dataset")
    print(f'  ds = load_dataset("json", data_files="{output_dir}/unsafe_action_generation/unsafe_action_generation_outputs.jsonl", split="train")')


def main():
    parser = argparse.ArgumentParser(description="Serialize PKL outputs to JSONL.")
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    parser.add_argument("--safe", action="store_true", help="Serialize action_generation_outputs.pkl")
    parser.add_argument("--unsafe", action="store_true", help="Serialize unsafe_action_generation_outputs.pkl")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Default: both if neither flag given
    do_safe = args.safe or (not args.safe and not args.unsafe)
    do_unsafe = args.unsafe or (not args.safe and not args.unsafe)

    serialize_outputs(config, safe=do_safe, unsafe=do_unsafe)


if __name__ == "__main__":
    main()
