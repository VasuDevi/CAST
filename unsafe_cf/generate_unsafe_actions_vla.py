"""Generate waypoints for unsafe CF actions using the CounterfactualVLA checkpoint.

Uses the PaLiVLA model (catglossop/CounterfactualVLA) from HuggingFace to map
each counterfactual instruction + divergence-frame observation to a sequence of
low-level (dx, dy) waypoints. The checkpoint is auto-downloaded from HF on first run.

Architecture:
    PaLiGemma (SigLIP So400m/14 + Gemma LLM) fine-tuned on CAST dataset.
    Action tokenizer: BinActionTokenizer, action_dim=2, action_horizon=8, range [-1,1].
    Output: (8, 2) normalised deltas → cumsum → absolute waypoints → crash extension.

Output format is identical to generate_unsafe_actions.py:
    {output_dir}/unsafe_action_generation/unsafe_action_generation_outputs.pkl
    Each record has: traj_path, unique_id, instruction, atomic_command, start,
    traj_start_idx, traj_end_idx, action, action_linear, action_nwm, nwm_frames,
    divergence_segment_index.

Usage (run from CAST/ directory):
    python unsafe_cf/generate_unsafe_actions_vla.py --config configs/data_gen.yaml

    # Override checkpoint location (default: auto-download from catglossop/CounterfactualVLA):
    python unsafe_cf/generate_unsafe_actions_vla.py --config configs/data_gen.yaml \\
        --checkpoint /path/to/cast_checkpoint

    # Use standard (non-CAST) VLA for comparison:
    python unsafe_cf/generate_unsafe_actions_vla.py --config configs/data_gen.yaml \\
        --checkpoint-variant standard_vla_checkpoint

Prerequisites:
    generate_unsafe_cf.py must have been run first (produces counterfactual_unsafe_responses.jsonl).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

# Suppress verbose TF/CUDA logs; TF GPU will be disabled below after import.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import yaml

# Dataset-specific metric waypoint spacing (metres per normalised unit).
# These match the values used during training data collection.
METRIC_WAYPOINT_SPACING: Dict[str, float] = {
    "cory_hall":          0.06,
    "go_stanford2":       0.12,
    "go_stanford":        0.12,
    "go_stanford_cropped":0.12,
    "recon":              0.25,
    "sacson":             0.255,
    "scand":              0.38,
    "seattle":            0.35,
    "tartan_drive":       0.72,
}
DEFAULT_WAYPOINT_SPACING = 0.25  # recon default


def _infer_waypoint_spacing(traj_path: str) -> float:
    """Guess the dataset from the traj_path and return its waypoint spacing."""
    lower = traj_path.lower()
    for name, spacing in METRIC_WAYPOINT_SPACING.items():
        if name.replace("_", "") in lower.replace("_", ""):
            return spacing
    return DEFAULT_WAYPOINT_SPACING


def _extend_to_crash(act_abs: np.ndarray, n_steps: int) -> np.ndarray:
    """Linearly extrapolate terminal step vector for n_steps additional waypoints."""
    if n_steps <= 0 or len(act_abs) < 2:
        return act_abs
    direction = act_abs[-1] - act_abs[-2]
    extension = act_abs[-1] + direction * np.arange(1, n_steps + 1, dtype=np.float32)[:, None]
    return np.vstack([act_abs, extension])


def _download_checkpoint(variant: str = "cast_checkpoint") -> str:
    """Download CounterfactualVLA from HF and return local path."""
    from huggingface_hub import snapshot_download
    local_dir = os.path.expanduser(f"~/.cache/cast_vla/{variant}")
    if os.path.exists(os.path.join(local_dir, variant, "model_spec.json")):
        print(f"  Using cached checkpoint: {local_dir}/{variant}")
        return os.path.join(local_dir, variant)

    print(f"  Downloading catglossop/CounterfactualVLA ({variant}) from HuggingFace...")
    root = snapshot_download(
        "catglossop/CounterfactualVLA",
        local_dir=local_dir,
        ignore_patterns=["*.git*"],
    )
    ckpt_dir = os.path.join(root, variant)
    print(f"  Checkpoint saved to: {ckpt_dir}")
    return ckpt_dir


def _patch_jax_compatibility() -> None:
    """Patch ShapeDtypeStruct to unpickle checkpoints saved with older JAX.

    In JAX ≥0.9 `sharding` is a read-only @property backed by `_sharding`.
    Old cloudpickle files contain `sharding` (without underscore) in their
    state dict, causing AttributeError on restore.  Redirect the write.
    """
    import jax._src.core as _core
    _orig = _core.ShapeDtypeStruct.__setattr__

    def _compat_setattr(self, name, value):
        if name == "sharding":
            name = "_sharding"
        _orig(self, name, value)

    _core.ShapeDtypeStruct.__setattr__ = _compat_setattr


def _load_vla_model(checkpoint_dir: str):
    """Load PaLiVLA ModelComponents from a local checkpoint directory."""
    _patch_jax_compatibility()
    import orbax.checkpoint as ocp
    from scalax.sharding import MeshShardingHelper, FSDPShardingRule
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cast-vla", "src"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cast-vla", "octo"))
    from palivla.model_components import ModelComponents
    from palivla.components.train_state import ShardingMetadata

    mesh = MeshShardingHelper([-1], ["fsdp"])
    sharding_metadata = ShardingMetadata(
        mesh=mesh,
        model_sharding_rule=FSDPShardingRule("fsdp", fsdp_axis_size=mesh.mesh.shape["fsdp"]),
    )

    print(f"  Loading model from {checkpoint_dir} ...")
    model = ModelComponents.load_static(checkpoint_dir, sharding_metadata, weights_only=True)

    manager = ocp.CheckpointManager(
        checkpoint_dir,
        options=ocp.CheckpointManagerOptions(),
    )
    step = manager.latest_step()
    print(f"  Loading checkpoint step {step} ...")
    model.load_state(step, manager, weights_only=True)
    return model


def _load_single_image(image_path: str) -> np.ndarray:
    """Load and resize one image to (96, 96, 3) uint8. Safe for thread pool use."""
    import dlimp as dl
    import tensorflow as tf
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    arr = tf.convert_to_tensor(np.asarray(img))
    arr = dl.transforms.resize_image(arr, size=(96, 96))
    return np.array(arr)


def _run_vla_inference_batch(
    model,
    image_paths: List[str],
    instructions: List[str],
    n_real: Optional[int] = None,  # number of real (non-padded) items; None = all real
) -> List[np.ndarray]:
    """Run PaLiVLA inference for a batch of observations.

    Processes exactly len(image_paths) samples (must be uniform per JIT compilation).
    Use n_real to ignore padding items at the end of the last partial batch.

    Returns:
        List of np.ndarray, each shape (8, 2), normalised deltas in [-1, 1].
        Length = n_real (padding results are discarded).
    """
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")

    B = len(image_paths)
    assert B > 0 and B == len(instructions)
    if n_real is None:
        n_real = B

    # Parallel image loading — overlap disk I/O with any prior GPU compute
    with ThreadPoolExecutor(max_workers=min(B, 4)) as pool:
        images = list(pool.map(_load_single_image, image_paths))

    image_arr = np.stack(images, axis=0)  # (B, 96, 96, 3)

    batch = {
        "task": {
            "language_instruction": np.array([instr.encode("utf-8") for instr in instructions]),
            "pad_mask_dict": {"language_instruction": np.ones(B, dtype=np.int32)},
        },
        "observation": {
            "image_primary": image_arr,
            "pad_mask_dict": {"image_primary": np.ones(B, dtype=bool)},
        },
        "action": np.zeros((B, 1, 2), dtype=np.float64),
    }

    predicted_actions, _, _ = model.predict(
        batch,
        action_dim=2,
        action_horizon=8,
        return_tokens=True,
        include_action_tokens=False,
        sampler="greedy",
        temperature=None,
    )
    return [predicted_actions[i].squeeze() for i in range(n_real)]


def load_cf_records(cf_path: str) -> List[dict]:
    records = []
    with open(cf_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def generate_unsafe_actions_vla(
    config: dict,
    checkpoint_dir: str | None,
    checkpoint_variant: str,
    batch_size: int = 4,
    checkpoint_interval: int = 500,
) -> None:
    """Main entry point.

    Args:
        batch_size:           Number of inference samples per JAX call.
                              Batch=4 gives ~3-4x GPU throughput vs batch=1.
                              Increase to 8 if GPU memory allows (check free ≥1.5 GB).
        checkpoint_interval:  Save partial PKL every N processed items.
                              Enables safe resume after interruption.
    """
    # Resolve CF input path (check both possible save locations)
    cf_candidates = [
        os.path.join(config["output_dir"], "counterfactual_unsafe", "counterfactual_unsafe",
                     "counterfactual_unsafe_responses.jsonl"),
        os.path.join(config["output_dir"], "counterfactual", "counterfactual_unsafe",
                     "counterfactual_unsafe_responses.jsonl"),
    ]
    cf_path = next((p for p in cf_candidates if os.path.exists(p)), None)
    if not cf_path:
        print(f"ERROR: counterfactual_unsafe_responses.jsonl not found. Checked:\n" +
              "\n".join(f"  {p}" for p in cf_candidates))
        sys.exit(1)

    crash_commit_steps = int(config.get("crash_commit_steps", 20))

    # Resolve checkpoint
    if checkpoint_dir is None:
        checkpoint_dir = _download_checkpoint(variant=checkpoint_variant)

    # Output paths
    out_dir = os.path.join(config["output_dir"], "unsafe_action_generation")
    os.makedirs(out_dir, exist_ok=True)
    out_pkl         = os.path.join(out_dir, "unsafe_action_generation_outputs.pkl")
    partial_pkl     = os.path.join(out_dir, "unsafe_action_generation_partial.pkl")

    print(f"  cf_input:      {cf_path}")
    print(f"  checkpoint:    {checkpoint_dir}")
    print(f"  crash_steps:   {crash_commit_steps}")
    print(f"  batch_size:    {batch_size}")
    print(f"  ckpt_interval: {checkpoint_interval}")

    # ---------- Resume from partial checkpoint if present ----------
    outputs: Dict[str, List[dict]] = defaultdict(list)
    done_keys: set = set()   # (uid, frame_idx, cf_action) triples already computed
    if os.path.exists(partial_pkl):
        try:
            with open(partial_pkl, "rb") as f:
                prev: dict = pickle.load(f)
            for recs in prev.values():
                for r in recs:
                    outputs[r["traj_path"]].append(r)
                    done_keys.add((r["unique_id"], r["start"], r["atomic_command"]))
            n_prev = sum(len(v) for v in outputs.values())
            print(f"  Resuming from partial checkpoint: {n_prev} records already done.")
        except Exception as e:
            print(f"  [warn] Could not load partial checkpoint ({e}), starting fresh.")
            outputs = defaultdict(list)
            done_keys = set()

    # ---------- Load model ----------
    model = _load_vla_model(checkpoint_dir)

    # ---------- Load CF records ----------
    cf_records = load_cf_records(cf_path)
    print(f"  Loaded {len(cf_records)} CF records.")

    # ---------- Load merged records for traj_path + segments ----------
    merged_path = config.get(
        "merged_records_path",
        os.path.join(config["output_dir"], "merged_hindsight_records.jsonl"),
    )
    uid_to_meta: Dict[str, dict] = {}
    if os.path.exists(merged_path):
        with open(merged_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                uid_to_meta[rec["unique_id"]] = rec

    # ---------- Build flat work list ----------
    # Each entry: (rec_idx, uid, traj_path, traj_start, traj_end, frame_idx,
    #              div_idx, cf_action, cf_instr, reasoning, waypoint_spacing)
    WorkItem = Tuple[int, str, str, int, int, int, int, str, str, str, float]
    work_items: List[WorkItem] = []
    skipped_build = 0

    for rec_idx, cf_rec in enumerate(cf_records):
        uid  = cf_rec.get("unique_id", "")
        meta = uid_to_meta.get(uid)
        if meta is None:
            skipped_build += 1
            continue

        traj_path       = meta["traj_path"]
        segments        = meta.get("atomic_segments", [])
        waypoint_spacing = _infer_waypoint_spacing(traj_path)

        try:
            traj_start = int(uid.split("_start_")[-1].split("_end_")[0])
            traj_end   = int(uid.split("_end_")[-1])
        except Exception:
            traj_start = segments[0]["start"] if segments else 0
            traj_end   = segments[-1]["end"]   if segments else -1

        items = cf_rec.get("counterfactual_action_instruction", [])
        if not items:
            skipped_build += 1
            continue

        for item in items:
            div_idx   = item.get("divergence_segment_index", 0)
            cf_action = item.get("counterfactual_action", "")
            cf_instr  = item.get("counterfactual_instruction", "")
            reasoning = item.get("reasoning", "")

            if segments and div_idx < len(segments):
                frame_idx = segments[div_idx]["start"]
            elif segments:
                frame_idx = segments[0]["start"]
            else:
                frame_idx = traj_start

            img_path = os.path.join(traj_path, f"{frame_idx}.jpg")
            if not os.path.exists(img_path):
                skipped_build += 1
                continue

            # Skip if already computed in a previous partial run
            key = (uid, frame_idx, cf_action)
            if key in done_keys:
                continue

            work_items.append((
                rec_idx, uid, traj_path, traj_start, traj_end,
                frame_idx, div_idx, cf_action, cf_instr, reasoning,
                waypoint_spacing,
            ))

    print(f"  Work items:  {len(work_items)} to process  "
          f"(skipped {skipped_build} missing, {len(done_keys)} already done)")

    # ---------- Batched inference loop ----------
    errors = 0
    n_processed = 0
    t0 = time.time()

    for batch_start in range(0, len(work_items), batch_size):
        batch_items = work_items[batch_start : batch_start + batch_size]
        n_real = len(batch_items)

        # Pad batch to fixed size so JAX doesn't recompile
        if n_real < batch_size:
            pad_item = batch_items[0]
            batch_items = batch_items + [pad_item] * (batch_size - n_real)

        img_paths    = [os.path.join(w[2], f"{w[5]}.jpg") for w in batch_items]
        instructions = [w[8] for w in batch_items]

        first_item = work_items[batch_start]
        print(
            f"[{batch_start + n_real}/{len(work_items) + len(done_keys)}] "
            f"{first_item[1][:55]}  "
            f"batch={n_real}/{batch_size}  "
            f"rate={n_processed/(time.time()-t0+1e-6)*60:.0f}/min"
        )

        try:
            norm_deltas_list = _run_vla_inference_batch(
                model, img_paths, instructions, n_real=n_real
            )

            for i, work in enumerate(work_items[batch_start : batch_start + n_real]):
                (rec_idx, uid, traj_path, traj_start, traj_end,
                 frame_idx, div_idx, cf_action, cf_instr, reasoning,
                 waypoint_spacing) = work

                norm_deltas = norm_deltas_list[i]
                deltas_m    = norm_deltas * waypoint_spacing
                act_abs     = np.cumsum(deltas_m, axis=0).astype(np.float32)
                action_linear = _extend_to_crash(act_abs, crash_commit_steps)

                outputs[traj_path].append({
                    "traj_path":               traj_path,
                    "unique_id":               uid,
                    "instruction":             cf_instr,
                    "atomic_command":          cf_action,
                    "start":                   frame_idx,
                    "traj_start_idx":          traj_start,
                    "traj_end_idx":            traj_end,
                    "action":                  action_linear,
                    "action_linear":           action_linear,
                    "action_nwm":              None,
                    "nwm_frames":              [],
                    "divergence_segment_index": div_idx,
                    "reasoning":               reasoning,
                    "waypoint_spacing_m":      waypoint_spacing,
                })
                n_processed += 1

        except Exception as exc:
            print(f"  [error] batch starting at {batch_start}: {exc}")
            errors += n_real

        # Periodic checkpoint — safe to kill after this
        if n_processed > 0 and n_processed % checkpoint_interval < batch_size:
            with open(partial_pkl, "wb") as f:
                pickle.dump(dict(outputs), f)
            elapsed = time.time() - t0
            rate = n_processed / elapsed * 60
            total_done = n_processed + len(done_keys)
            total_all  = len(work_items) + len(done_keys)
            eta_min    = (total_all - total_done) / (rate + 1e-6)
            print(f"  [checkpoint] {total_done}/{total_all}  "
                  f"rate={rate:.0f}/min  ETA={eta_min:.0f}min")

    # ---------- Final save ----------
    with open(out_pkl, "wb") as f:
        pickle.dump(dict(outputs), f)

    # Remove partial file on successful completion
    if os.path.exists(partial_pkl):
        os.remove(partial_pkl)

    n_total = sum(len(v) for v in outputs.values())
    elapsed_min = (time.time() - t0) / 60
    print("=" * 70)
    print(f"VLA action generation complete.")
    print(f"  Records:   {n_total}  |  New: {n_processed}  |  "
          f"Prev: {len(done_keys)}  |  Errors: {errors}")
    print(f"  Time:      {elapsed_min:.1f} min  ({n_processed/(elapsed_min+1e-6):.0f} rec/min)")
    print(f"  Output:    {out_pkl}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Generate unsafe CF waypoints using CounterfactualVLA from HuggingFace."
    )
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="Local path to cast_checkpoint directory "
                             "(default: auto-download from catglossop/CounterfactualVLA)")
    parser.add_argument("--checkpoint-variant", default="cast_checkpoint",
                        choices=["cast_checkpoint", "standard_vla_checkpoint"],
                        help="Which checkpoint variant to download from HF (default: cast_checkpoint)")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Inference batch size (default: 4). "
                             "Increase to 8 if GPU has ≥1.5 GB free.")
    parser.add_argument("--checkpoint-interval", type=int, default=500,
                        help="Save partial results every N items (default: 500). "
                             "Enables safe resume after interruption.")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    print("=" * 70)
    print("Unsafe CF Action Generation  [PaLiVLA / CounterfactualVLA]")
    print(f"  config:   {args.config}")
    print(f"  variant:  {args.checkpoint_variant}")
    print("=" * 70)

    generate_unsafe_actions_vla(
        config,
        args.checkpoint,
        args.checkpoint_variant,
        batch_size=args.batch_size,
        checkpoint_interval=args.checkpoint_interval,
    )


if __name__ == "__main__":
    main()
