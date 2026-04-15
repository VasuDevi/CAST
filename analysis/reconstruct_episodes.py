"""Reconstruct long-horizon GNM-format trajectories from atomic TFRecord shards.

The pre-downloaded atomic_datasets/ TFRecords contain embedded PNG images and
position/yaw arrays. This script groups segments by their base trajectory name
(from episode_metadata/file_path) and sorts by chunk index to reassemble full
runs — without needing to download raw GNM data.

Output: one directory per trajectory in GNM format:
    {output_dir}/{dataset_name}/{base_traj_name}/
        traj_data.pkl   — {"position": (N,2), "yaw": (N,)} numpy arrays
        0.jpg, 1.jpg, …  — decoded frames in temporal order

These directories are compatible with discretize_trajectory() and the full CAST
hindsight + filter + unsafe CF pipeline. Point dataset_path in data_gen.yaml at
{output_dir} to run the pipeline.

Important: episode_id in the TFRecord is a per-shard integer counter, NOT a
shared key across action classes. The correct grouping key is the base trajectory
name extracted from file_path by stripping the "_chunk_N" suffix. Temporal
ordering uses the chunk index N.

Usage:
    python analysis/reconstruct_episodes.py \\
        --atomic-dir /home/vasu/thesis_work/atomic_datasets \\
        --output-dir /path/to/reconstructed_trajectories \\
        [--min-chunks 2] [--max-trajs 0]
"""
from __future__ import annotations

import argparse
import io
import os
import pickle
import re
from collections import defaultdict
from typing import Dict, List, NamedTuple, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# TFRecord parsing without importing tensorflow_datasets
# ---------------------------------------------------------------------------

def _iter_tfrecord(shard_path: str):
    """Yield raw serialised Example protos from a TFRecord file."""
    import tensorflow as tf
    ds = tf.data.TFRecordDataset(shard_path)
    for raw in ds:
        yield raw.numpy()


def _parse_example(raw_bytes: bytes) -> dict:
    """Parse a tf.train.Example into a plain Python dict."""
    import tensorflow as tf
    ex = tf.train.Example()
    ex.ParseFromString(raw_bytes)
    feat = ex.features.feature

    def _bytes(key):
        return [v for v in feat[key].bytes_list.value]

    def _floats(key):
        return list(feat[key].float_list.value)

    def _ints(key):
        return list(feat[key].int64_list.value)

    file_path = _bytes("episode_metadata/file_path")[0].decode("utf-8")
    images = _bytes("steps/observation/image")          # list of PNG bytes
    positions_flat = _floats("steps/observation/position")  # T*2 floats
    yaws_flat = _floats("steps/observation/yaw")            # T floats
    lang = _bytes("steps/language_instruction")[0].decode("utf-8") if feat["steps/language_instruction"].bytes_list.value else ""

    T = len(yaws_flat)
    positions = np.array(positions_flat, dtype=np.float64).reshape(T, 2)
    yaws = np.array(yaws_flat, dtype=np.float64)

    return {
        "file_path": file_path,
        "images": images,       # list of T PNG byte strings
        "position": positions,  # (T, 2)
        "yaw": yaws,            # (T,)
        "language_instruction": lang,
    }


# ---------------------------------------------------------------------------
# Path parsing helpers
# ---------------------------------------------------------------------------

_CHUNK_RE = re.compile(r"^(.+)_chunk_(\d+)$")


def _parse_file_path(file_path: str) -> Tuple[str, str, int]:
    """Parse a TFRecord file_path into (dataset_name, base_traj_name, chunk_idx).

    file_path examples:
      /hdd/lcbc_datasets/atomic_dataset/train/recon/go_forward/jackal_2019-08-20-14-00-33_16_r00_chunk_10
      /hdd/lcbc_datasets/atomic_dataset/train/go_stanford2/go_forward/Dec-06-2022-bww8_00000008_0_chunk_31
    """
    parts = file_path.rstrip("/").split("/")
    # last part is the segment dir name
    seg_name = parts[-1]
    m = _CHUNK_RE.match(seg_name)
    if m:
        base_name = m.group(1)
        chunk_idx = int(m.group(2))
    else:
        base_name = seg_name
        chunk_idx = 0

    # Identify dataset name: look for known dataset keywords in path
    dataset_name = "unknown"
    for part in parts:
        if part in {"recon", "go_stanford2", "go_stanford", "scand", "tartandrive", "sacson"}:
            dataset_name = part
            break
    # Fallback: use grandparent of action class dir
    if dataset_name == "unknown" and len(parts) >= 3:
        dataset_name = parts[-3]

    return dataset_name, base_name, chunk_idx


# ---------------------------------------------------------------------------
# Main reconstruction logic
# ---------------------------------------------------------------------------

_ACTION_DIR_TO_LABEL = {
    "atomic_forward_dataset":      "go forward",
    "atomic_turn_left_dataset":    "turn left",
    "atomic_turn_right_dataset":   "turn right",
    "atomic_stop_dataset":         "stop",
    "atomic_adjust_left_dataset":  "adjust left",
    "atomic_adjust_right_dataset": "adjust right",
}


class _Segment(NamedTuple):
    chunk_idx: int
    images: List[bytes]
    position: np.ndarray
    yaw: np.ndarray
    atomic_label: str          # e.g. "go forward"
    language_instruction: str  # same as atomic_label from TFRecord


def reconstruct_episodes(
    atomic_dir: str,
    output_dir: str,
    min_chunks: int = 1,
    max_trajs: int = 0,
) -> None:
    """Read all atomic TFRecord shards and write GNM-format trajectory dirs.

    Args:
        atomic_dir:  Root of atomic_datasets/ (contains action_*_dataset/ subdirs).
        output_dir:  Destination; one subdir per reconstructed trajectory.
        min_chunks:  Skip trajectories with fewer than this many segments.
        max_trajs:   Stop after this many trajectories (0 = no limit).
    """
    import tensorflow as tf  # import here so the rest of the module is importable without TF

    action_dirs = [
        d for d in sorted(os.listdir(atomic_dir))
        if os.path.isdir(os.path.join(atomic_dir, d)) and d.endswith("_dataset")
    ]
    if not action_dirs:
        raise FileNotFoundError(f"No *_dataset directories found in {atomic_dir}")

    print(f"Found {len(action_dirs)} action class directories: {action_dirs}")

    # traj_key → list[_Segment], where traj_key = (dataset_name, base_traj_name)
    traj_segments: Dict[Tuple[str, str], List[_Segment]] = defaultdict(list)

    total_records = 0
    for action_dir in action_dirs:
        version_dir = os.path.join(atomic_dir, action_dir, "1.0.0")
        if not os.path.isdir(version_dir):
            print(f"  [skip] {action_dir}: no 1.0.0/ dir")
            continue

        atomic_label = _ACTION_DIR_TO_LABEL.get(action_dir, action_dir.replace("_dataset", "").replace("atomic_", "").replace("_", " "))

        shards = sorted(
            f for f in os.listdir(version_dir)
            if not f.startswith(".") and (f.endswith(".tfrecord") or ".tfrecord-" in f)
        )
        print(f"  {action_dir} ({atomic_label!r}): {len(shards)} shards", flush=True)

        for shard_name in shards:
            shard_path = os.path.join(version_dir, shard_name)
            try:
                for raw_bytes in _iter_tfrecord(shard_path):
                    rec = _parse_example(raw_bytes)
                    dataset_name, base_name, chunk_idx = _parse_file_path(rec["file_path"])
                    key = (dataset_name, base_name)
                    traj_segments[key].append(
                        _Segment(
                            chunk_idx=chunk_idx,
                            images=rec["images"],
                            position=rec["position"],
                            yaw=rec["yaw"],
                            atomic_label=atomic_label,
                            language_instruction=rec["language_instruction"] or atomic_label,
                        )
                    )
                    total_records += 1
            except Exception as e:
                print(f"    [warn] shard {shard_name}: {e}")

    print(f"\nTotal records read: {total_records}")
    print(f"Unique trajectories found: {len(traj_segments)}")

    # Filter and sort
    valid = {
        k: sorted(segs, key=lambda s: s.chunk_idx)
        for k, segs in traj_segments.items()
        if len(segs) >= min_chunks
    }
    print(f"Trajectories with >= {min_chunks} chunks: {len(valid)}")

    if max_trajs > 0:
        valid = dict(list(valid.items())[:max_trajs])
        print(f"Limited to {max_trajs} trajectories.")

    written = 0
    skipped = 0
    for (dataset_name, base_name), segments in valid.items():
        traj_out = os.path.join(output_dir, dataset_name, base_name)
        os.makedirs(traj_out, exist_ok=True)

        # Concatenate positions, yaws, and per-frame atomic labels across all chunks
        positions = np.concatenate([s.position for s in segments], axis=0)
        yaws = np.concatenate([s.yaw for s in segments], axis=0)

        # Per-frame atomic label (string per timestep, same for all frames in a segment)
        atomic_labels = []
        for s in segments:
            atomic_labels.extend([s.atomic_label] * len(s.yaw))

        if positions.shape[0] < 2:
            skipped += 1
            continue

        traj_data = {
            "position": positions,          # (N, 2)  — required by CAST pipeline
            "yaw": yaws,                    # (N,)    — required by CAST pipeline
            "atomic_labels": atomic_labels, # list[str] length N — one per frame
        }
        with open(os.path.join(traj_out, "traj_data.pkl"), "wb") as f:
            pickle.dump(traj_data, f)

        # Write images
        frame_idx = 0
        for seg in segments:
            for png_bytes in seg.images:
                try:
                    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                    img.save(os.path.join(traj_out, f"{frame_idx}.jpg"), quality=95)
                except Exception as e:
                    # Write a blank frame to keep indices consistent
                    Image.new("RGB", (128, 128), (128, 128, 128)).save(
                        os.path.join(traj_out, f"{frame_idx}.jpg")
                    )
                frame_idx += 1

        written += 1
        if written % 100 == 0:
            print(f"  Written {written} trajectories…", flush=True)

    print("=" * 70)
    print(f"Done. Written: {written}, skipped (too short): {skipped}")
    print(f"Output root: {output_dir}")
    print(f"\nNext step — set in data_gen.yaml:")
    print(f"  dataset_path: \"{output_dir}\"")
    print(f"Then run:")
    print(f"  python generate_cast_dataset.py --hindsight-step --config configs/data_gen.yaml")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct GNM-format trajectories from atomic TFRecord shards."
    )
    parser.add_argument(
        "--atomic-dir",
        required=True,
        help="Root of atomic_datasets/ (contains *_dataset/ subdirs).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Destination directory for reconstructed trajectories.",
    )
    parser.add_argument(
        "--min-chunks",
        type=int,
        default=1,
        help="Skip trajectories with fewer segments than this (default: 1).",
    )
    parser.add_argument(
        "--max-trajs",
        type=int,
        default=0,
        help="Stop after writing this many trajectories (0 = no limit).",
    )
    args = parser.parse_args()
    reconstruct_episodes(
        atomic_dir=args.atomic_dir,
        output_dir=args.output_dir,
        min_chunks=args.min_chunks,
        max_trajs=args.max_trajs,
    )


if __name__ == "__main__":
    main()
