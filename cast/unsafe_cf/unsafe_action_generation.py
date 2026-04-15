"""Generate atomic-policy waypoints for unsafe counterfactual trajectories.

Reads counterfactual_unsafe_responses.jsonl (output of generate_unsafe_cf.py)
and runs the pre-trained atomic policy conditioned on each proposed unsafe action
to produce the waypoint sequence the robot would follow if it executed that action.

Output mirrors action_generation.py's format (dict keyed by traj_path, list of
records per trajectory) plus `divergence_segment_index` added by the unsafe pipeline.

Output file:
    {output_dir}/unsafe_action_generation/unsafe_action_generation_outputs.pkl

Format of each record in the output list:
    {
        "traj_path": str,
        "unique_id": str,         # chunk-level uid from filter step
        "instruction": str,       # counterfactual_instruction (5-10 words)
        "atomic_command": str,    # counterfactual_action (one of base_actions)
        "start": int,             # divergence frame index (absolute frame number)
        "traj_start_idx": int,    # chunk start frame
        "traj_end_idx": int,      # chunk end frame
        "action": np.ndarray,     # primary trajectory (NWM if enabled, else linear)
        "action_linear": np.ndarray,  # linear crash extension (always present)
        "action_nwm": np.ndarray | None,  # NWM crash commit (None if NWM disabled/failed)
        "nwm_frames": list[bytes],    # NWM-predicted JPEG frames (empty if NWM disabled)
        "divergence_segment_index": int,
    }

Crash strategies:
    Linear (default, crash_commit_steps=20): linearly extrapolates the terminal step vector
    for N additional waypoints, ensuring the trajectory physically reaches the obstacle.

    NWM (use_nwm_rollout: true): runs the NWM autoregressively on the model-output waypoints
    to synthesise future egocentric frames, then feeds those frames as visual context to the
    diffusion policy for a "go forward" crash commit pass. This produces waypoints that reflect
    what the robot would see approaching the obstacle, rather than blind linear extrapolation.

    When NWM is enabled, both action_linear and action_nwm are stored. Set
    compare_rollouts: true to have safety_margin.py evaluate both for direct comparison.
"""
from __future__ import annotations

import io as _io
import json
import os
import pickle as pkl
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from PIL import Image

from cast.atomic_model.model.atomic_model import AtomicModel
from cast.atomic_model.model.vision_encoder import VisionLanguageEncoder
from cast.atomic_model.train.training.train_eval_loop import load_model
from cast.atomic_model.train.training.train_utils import model_output, replace_bn_with_gn
from cast.atomic_model.utils.data_utils import resize_and_aspect_crop
from cast.data.utils.action_generation import get_model, t5_embed, _transform_images
from cast.data.utils.common import (
    base_actions,
    get_trajectory_paths,
    load_all_images_paths,
    load_trajectory_data,
)
from cast.data.utils.counterfactual import build_cast_trajectory_records
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler


def _extend_to_crash(act_abs: np.ndarray, n_steps: int) -> np.ndarray:
    """Linearly extrapolate the terminal step vector for n_steps additional waypoints.

    Continues at the same heading and step size as the last model-generated step,
    driving the trajectory into (and through) the target obstacle.
    """
    if n_steps <= 0 or len(act_abs) < 2:
        return act_abs
    direction = act_abs[-1] - act_abs[-2]  # terminal step vector (world coords, preserves spacing)
    extension = act_abs[-1] + direction * np.arange(1, n_steps + 1, dtype=np.float32)[:, None]
    return np.vstack([act_abs, extension])


def _unsafe_cf_output_path(config: dict) -> str:
    """Path to counterfactual_unsafe_responses.jsonl."""
    return os.path.join(
        config["output_dir"],
        "counterfactual_unsafe",
        "counterfactual_unsafe",
        "counterfactual_unsafe_responses.jsonl",
    )


def _load_unsafe_cf_responses(config: dict) -> dict:
    """Load unsafe CF responses keyed by unique_id."""
    path = _unsafe_cf_output_path(config)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"counterfactual_unsafe_responses.jsonl not found at {path}\n"
            "Run generate_unsafe_cf.py first."
        )
    by_id: dict = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_id[row["unique_id"]] = row
    return by_id


def generate_unsafe_actions(config: Dict[str, Any]) -> None:
    """Run atomic policy to generate waypoints for all unsafe CF records.

    Reads `counterfactual_unsafe_responses.jsonl`, maps each
    `divergence_segment_index` to an actual frame index via
    `build_cast_trajectory_records`, then runs the atomic model
    conditioned on `counterfactual_action` to produce waypoints.

    Writes:
        {output_dir}/unsafe_action_generation/unsafe_action_generation_outputs.pkl

    Config keys used (same as action_generation.py):
        action_model.model_config  — path to atomic_model.yaml
        action_model.model_path    — path to trained checkpoint
        data_config_path           — path to data config with action_stats
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = os.path.join(config["output_dir"], "unsafe_action_generation")
    os.makedirs(out_dir, exist_ok=True)

    unsafe_cf_by_id = _load_unsafe_cf_responses(config)
    print(f"Loaded {len(unsafe_cf_by_id)} unsafe CF records.")

    # Use merged JSONL (same source as counterfactual_unsafe.py — no filter step needed).
    # Falls back to build_cast_trajectory_records if merged JSONL is absent.
    from cast.unsafe_cf.counterfactual_unsafe import _load_merged_records
    merged_path = config.get(
        "merged_records_path",
        os.path.join(config["output_dir"], "merged_hindsight_records.jsonl"),
    )
    if os.path.exists(merged_path):
        print(f"Loading trajectory records from merged JSONL: {merged_path}")
        traj_records = _load_merged_records(merged_path)
    else:
        print(f"[warn] merged JSONL not found, falling back to build_cast_trajectory_records")
        traj_records = build_cast_trajectory_records(config)
    records_by_id = {r["unique_id"]: r for r in traj_records}
    print(f"Loaded {len(records_by_id)} trajectory chunk records.")

    # Load atomic model
    action_model_cfg = config.get("action_model")
    if action_model_cfg is None:
        raise KeyError("Missing `action_model` section in data_gen.yaml.")

    with open(action_model_cfg["model_config"], "r") as f:
        model_config = yaml.safe_load(f)
    image_size = tuple(model_config.get("image_size", (96, 96)))

    with open(config["data_config_path"], "r") as f:
        data_config = yaml.safe_load(f)

    model, noise_scheduler = get_model(model_config)
    ckpt = torch.load(action_model_cfg["model_path"], map_location=device)
    load_model(model, ckpt)
    model.to(device)
    model.eval()

    crash_commit_steps = int(config.get("crash_commit_steps", 20))
    use_nwm = config.get("use_nwm_rollout", False)
    nwm_n_steps = int(config.get("nwm_n_steps", 8))
    nwm_context_frames = int(config.get("context_frames", 4))
    compare_rollouts = config.get("compare_rollouts", use_nwm)

    nwm = None
    if use_nwm:
        try:
            from cast.unsafe_cf.nwm_rollout import NWMRollout
            nwm = NWMRollout.from_config(config)
            print("[NWM] Enabled for action generation crash commit.")
        except Exception as e:
            print(f"[NWM] Load failed: {e}. Using linear extension only.")
            nwm = None

    # Precompute atomic action embeddings
    action_embeddings: Dict[str, torch.Tensor] = {
        a: t5_embed(a, device=device) for a in base_actions
    }

    traj_cache: dict = {}
    outputs_by_traj: dict = defaultdict(list)
    batch_size = model_config.get("batch_size", 1)
    skipped = 0

    for uid, unsafe_rec in unsafe_cf_by_id.items():
        rec = records_by_id.get(uid)
        if rec is None:
            print(f"  [skip] {uid}: no matching trajectory record")
            skipped += 1
            continue

        cf_items = unsafe_rec.get("counterfactual_action_instruction", [])
        if not cf_items:
            print(f"  [skip] {uid}: no counterfactual items")
            skipped += 1
            continue

        segments = rec["atomic_segments"]
        if not segments:
            print(f"  [skip] {uid}: no atomic segments")
            skipped += 1
            continue

        traj_path = rec["traj_path"]
        traj_start_idx = segments[0]["start"]
        traj_end_idx = segments[-1]["end"] if segments[-1]["end"] != -1 else segments[-1]["start"]

        if traj_path not in traj_cache:
            traj_cache[traj_path] = load_trajectory_data(traj_path)
        traj_data = traj_cache[traj_path]

        dataset_name = traj_path.split("/")[-2]
        metric_waypoint_spacing = data_config.get(dataset_name, {}).get("metric_waypoint_spacing", 0.12)

        img_paths_all = load_all_images_paths(traj_path)

        # Gather valid CF items for batching — each item now carries its own divergence_segment_index
        instrs: List[str] = []
        cmds: List[str] = []
        div_idxs: List[int] = []
        context_tensors: List[torch.Tensor] = []
        last_positions: List[np.ndarray] = []
        last_yaws: List[float] = []

        for item in cf_items:
            instruction = item.get("counterfactual_instruction")
            command = item.get("counterfactual_action")
            div_idx = item.get("divergence_segment_index")

            if not instruction or not command or command not in base_actions:
                continue
            if not isinstance(div_idx, int) or div_idx < 0 or div_idx >= len(segments):
                print(f"  [skip item] {uid}: invalid divergence_segment_index {div_idx!r} "
                      f"(n_segments={len(segments)})")
                continue

            divergence_frame = segments[div_idx]["start"]

            min_ctx = max(0, divergence_frame - model_config["context_size"])
            ctx_paths = img_paths_all[min_ctx: divergence_frame + 1]
            if len(ctx_paths) < model_config["context_size"]:
                print(f"  [skip item] {uid}: not enough context frames at divergence {divergence_frame}")
                continue

            ctx_imgs = [Image.open(p) for p in ctx_paths]
            ctx_tensor = _transform_images(ctx_imgs, image_size).to(device)

            instrs.append(instruction)
            cmds.append(command)
            div_idxs.append(div_idx)
            context_tensors.append(ctx_tensor)
            last_positions.append(np.asarray(traj_data["position"][divergence_frame], dtype=np.float32))
            last_yaws.append(float(traj_data["yaw"][divergence_frame]))

        if not instrs:
            print(f"  [skip] {uid}: no valid CF items after filtering")
            skipped += 1
            continue

        print(f"  {uid}: n_cf={len(instrs)}, divergence frames={[segments[d]['start'] for d in div_idxs]}")

        for b_start in range(0, len(instrs), batch_size):
            b_end = min(b_start + batch_size, len(instrs))
            batch_ctxs = torch.cat(context_tensors[b_start:b_end], dim=0)
            batch_cmds = cmds[b_start:b_end]
            batch_instrs = instrs[b_start:b_end]
            batch_positions = last_positions[b_start:b_end]
            batch_yaws = last_yaws[b_start:b_end]
            batch_div_idxs = div_idxs[b_start:b_end]

            batch_prompt_embs = torch.cat(
                [action_embeddings[c].to(device).unsqueeze(0) for c in batch_cmds], dim=0
            )

            pred_horizon = model_config["len_traj_pred"]

            # Phase 1: counterfactual action (divergence direction)
            rollout_p1 = model_output(
                model=model,
                noise_scheduler=noise_scheduler,
                batch_obs_images=batch_ctxs,
                batch_lang_embeddings=batch_prompt_embs,
                pred_horizon=pred_horizon,
                action_dim=2,
                num_samples=1,
                batch_size=b_end - b_start,
                device=device,
            )
            actions_p1 = rollout_p1["actions"].detach().cpu().numpy()  # (B, T, 2)
            actions_p1 = actions_p1 - actions_p1[:, [0], :]

            # Phase 2: "go forward" only for rotational divergences — commits into the new heading.
            # Translational actions (go forward, stop) don't need a second phase.
            _rotational = {"turn left", "turn right", "adjust left", "adjust right"}
            needs_phase2 = [c in _rotational for c in batch_cmds]

            actions_p2 = None
            if any(needs_phase2):
                fwd_emb = action_embeddings["go forward"].to(device).unsqueeze(0)
                fwd_embs = fwd_emb.expand(b_end - b_start, -1, -1)
                rollout_p2 = model_output(
                    model=model,
                    noise_scheduler=noise_scheduler,
                    batch_obs_images=batch_ctxs,
                    batch_lang_embeddings=fwd_embs,
                    pred_horizon=pred_horizon,
                    action_dim=2,
                    num_samples=1,
                    batch_size=b_end - b_start,
                    device=device,
                )
                actions_p2 = rollout_p2["actions"].detach().cpu().numpy()  # (B, T, 2)
                actions_p2 = actions_p2 - actions_p2[:, [0], :]

            for i in range(actions_p1.shape[0]):
                last_pos = batch_positions[i]
                last_yaw = batch_yaws[i]
                item_div_idx = batch_div_idxs[i]
                item_divergence_frame = segments[item_div_idx]["start"]

                def _rotate_and_translate(rel_acts, origin_pos, origin_yaw):
                    """Convert relative predicted waypoints to absolute world coordinates."""
                    rot = np.array(
                        [[np.cos(origin_yaw), -np.sin(origin_yaw)],
                         [np.sin(origin_yaw),  np.cos(origin_yaw)]],
                        dtype=np.float32,
                    )
                    rotated = (rot @ rel_acts.T).T  # (T, 2)
                    return rotated * metric_waypoint_spacing + origin_pos

                # Phase 1 absolute waypoints
                act_abs_p1 = _rotate_and_translate(actions_p1[i], last_pos, last_yaw)  # (T, 2)

                is_rotational = batch_cmds[i] in _rotational
                if is_rotational and actions_p2 is not None:
                    p1_end_pos = act_abs_p1[-1]
                    if len(act_abs_p1) >= 2:
                        delta = act_abs_p1[-1] - act_abs_p1[-2]
                        p1_end_yaw = float(np.arctan2(delta[1], delta[0]))
                    else:
                        p1_end_yaw = last_yaw
                    act_abs_p2 = _rotate_and_translate(actions_p2[i], p1_end_pos, p1_end_yaw)
                    act_abs_model = np.vstack([act_abs_p1, act_abs_p2])  # (2T, 2)
                    commit_cmd = "go forward"
                else:
                    act_abs_model = act_abs_p1  # (T, 2)
                    act_abs_p2 = None
                    commit_cmd = None

                # --- Linear crash extension (always computed) ---
                action_linear = _extend_to_crash(act_abs_model, crash_commit_steps)

                # --- NWM crash commit (optional) ---
                # Runs the diffusion policy conditioned on NWM-predicted visual context
                # at the end of the model-output trajectory, producing crash waypoints
                # that reflect what the robot would actually see approaching the obstacle.
                action_nwm: Optional[np.ndarray] = None
                nwm_frames_bytes: List[bytes] = []
                if nwm is not None:
                    try:
                        _tmp_rec = {"action": act_abs_model, "start": item_divergence_frame}
                        nwm_frames_bytes, _ = nwm.rollout_from_record(
                            traj_path=traj_path,
                            ag_rec=_tmp_rec,
                            traj_data=traj_data,
                            context_frames=nwm_context_frames,
                            n_steps=nwm_n_steps,
                        )
                        # Use last context_size NWM frames as diffusion policy input
                        n_ctx = model_config["context_size"]
                        nwm_pils = [Image.open(_io.BytesIO(b)) for b in nwm_frames_bytes[-n_ctx:]]
                        while len(nwm_pils) < n_ctx:
                            nwm_pils.insert(0, nwm_pils[0])
                        nwm_ctx = _transform_images(nwm_pils, image_size).to(device)

                        # Estimate position/yaw at end of model-output trajectory
                        nwm_end_pos = act_abs_model[-1]
                        if len(act_abs_model) >= 2:
                            d = act_abs_model[-1] - act_abs_model[-2]
                            nwm_end_yaw = float(np.arctan2(d[1], d[0]))
                        else:
                            nwm_end_yaw = last_yaw

                        # Run "go forward" crash commit conditioned on NWM visual context
                        fwd_emb_single = action_embeddings["go forward"].to(device).unsqueeze(0)
                        crash_rollout = model_output(
                            model=model,
                            noise_scheduler=noise_scheduler,
                            batch_obs_images=nwm_ctx,
                            batch_lang_embeddings=fwd_emb_single,
                            pred_horizon=pred_horizon,
                            action_dim=2,
                            num_samples=1,
                            batch_size=1,
                            device=device,
                        )
                        crash_rel = crash_rollout["actions"][0].detach().cpu().numpy()
                        crash_rel = crash_rel - crash_rel[[0], :]
                        crash_abs = _rotate_and_translate(crash_rel, nwm_end_pos, nwm_end_yaw)
                        action_nwm = np.vstack([act_abs_model, crash_abs])
                    except Exception as _nwm_err:
                        print(f"  [warn] {uid} NWM crash commit failed: {_nwm_err}")
                        action_nwm = None
                        nwm_frames_bytes = []

                # Primary action: NWM-extended if available, else linear
                act_abs_final = action_nwm if action_nwm is not None else action_linear

                outputs_by_traj[traj_path].append({
                    "traj_path": traj_path,
                    "unique_id": uid,
                    "instruction": batch_instrs[i],
                    "atomic_command": batch_cmds[i],
                    "commit_command": commit_cmd,
                    "start": item_divergence_frame,
                    "traj_start_idx": traj_start_idx,
                    "traj_end_idx": traj_end_idx,
                    "action": act_abs_final,          # primary: NWM if available, else linear
                    "action_linear": action_linear,   # always present: linear crash extension
                    "action_nwm": action_nwm,         # None if NWM disabled or failed
                    "nwm_frames": nwm_frames_bytes,   # JPEG bytes for safety_margin.py
                    "action_phase1": act_abs_p1,
                    "action_phase2": act_abs_p2,
                    "divergence_segment_index": item_div_idx,
                })

    out_path = os.path.join(out_dir, "unsafe_action_generation_outputs.pkl")
    with open(out_path, "wb") as f:
        pkl.dump(dict(outputs_by_traj), f)

    total = sum(len(v) for v in outputs_by_traj.values())
    print("=" * 80)
    print(f"Unsafe action generation complete: {total} waypoint records across "
          f"{len(outputs_by_traj)} trajectories. Skipped {skipped} chunk records.")
    print(f"Output: {out_path}")
    print("=" * 80)
