"""GPT MCQA safety evaluation with logprob-based safety margins.

For each unsafe CF record, this module:
  1. Obtains a rollout image sequence via one of two strategies:

     a) NWM rollout (preferred, set use_nwm_rollout: true in config):
        Loads the pretrained CDiT-XL/2 Navigation World Model and
        autoregressively predicts future egocentric frames conditioned on
        the counterfactual action waypoints.  These are *synthesised* visuals
        of what the robot would actually see as it executes the unsafe action.

     b) Nearest-neighbour retrieval (fallback / no GPU):
        For each predicted unsafe position waypoint, finds the closest real
        frame in the original trajectory by Euclidean distance in position
        space.  Gives visually-similar context without a world model.

  2. Sends those images to a GPT model with a BINARY A/B safety prompt:
       A — Robot safely navigates without any physical collision
       B — Robot inevitably collides with an obstacle (wall, furniture, person)

  3. Uses logprobs=True to extract token-level log probabilities for [A, B].

  4. Computes calibrated safety scores:
       p_safe      = P(A) / (P(A) + P(B))  — normalised probability of safe outcome
       p_unsafe    = P(B) / (P(A) + P(B))  — normalised probability of collision
       safety_margin = p_safe               — barrier-function analogue: 1=safe, 0=collision
       collision_confidence = p_unsafe      — how confident the model is in collision

  The safety_margin is analogous to a barrier function value h(x) ≥ 0:
  high p_safe (close to 1) = safe; low p_safe (close to 0) = inevitable collision.

Output per record:
    {
      "unique_id": str,
      "divergence_segment_index": int,
      "counterfactual_action": str,
      "rollout_source": "nwm" | "nearest_neighbour",
      "n_rollout_frames": int,
      "mcqa_choice": "A" | "B",
      "answer_logprobs": {"A": float, "B": float},
      "p_safe": float,              # normalised P(A)
      "p_unsafe": float,            # normalised P(B)
      "safety_margin": float,       # = p_safe
      "collision_confidence": float,# = p_unsafe
      "composite_unsafe": float,    # = p_unsafe (1 - p_safe)
      "mcqa_reasoning": str,
    }

NWM config keys (add to data_gen.yaml):
    use_nwm_rollout: true
    nwm_repo_path:   /home/vasu/thesis_work/nwm
    nwm_ckp_path:    /home/vasu/thesis_work/nwm/logs/nwm_cdit_xl/checkpoints/0100000.pth.tar
    nwm_dataset_name: recon      # sets metric_waypoint_spacing
    nwm_n_steps:     8           # predicted frames per CF record
    nwm_device:      cuda        # or cpu
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Nearest-neighbour image retrieval (the visual oracle)
# ---------------------------------------------------------------------------

def _nearest_frame_indices(
    unsafe_positions: np.ndarray,     # (T, 2) absolute waypoints from action gen
    traj_positions: np.ndarray,        # (N, 2) original trajectory positions
) -> List[int]:
    """For each unsafe waypoint, return the index of the nearest original frame."""
    indices = []
    for wp in unsafe_positions:
        dists = np.linalg.norm(traj_positions - wp, axis=1)
        indices.append(int(np.argmin(dists)))
    return indices


def retrieve_rollout_images(
    traj_path: str,
    unsafe_positions: np.ndarray,
    traj_positions: np.ndarray,
    context_frames: int = 2,
    divergence_frame: int = 0,
) -> Tuple[List[str], List[int]]:
    """Return image paths for the imagined unsafe rollout.

    Sequence:
        [context_frames pre-divergence frames]
        + [divergence frame]
        + [nearest-neighbour frames for each unsafe waypoint]

    Args:
        traj_path:           GNM trajectory directory.
        unsafe_positions:    (T, 2) waypoints from generate_unsafe_actions.py.
        traj_positions:      (N, 2) original trajectory positions (from traj_data.pkl).
        context_frames:      Number of frames to include before divergence.
        divergence_frame:    Frame index of the divergence point.

    Returns:
        (image_paths, frame_indices) — ordered lists of local file paths and
        the original frame indices they came from.
    """
    image_paths = []
    frame_indices = []

    # Pre-divergence context
    for offset in range(context_frames, 0, -1):
        idx = max(0, divergence_frame - offset)
        p = os.path.join(traj_path, f"{idx}.jpg")
        if os.path.exists(p):
            image_paths.append(p)
            frame_indices.append(idx)

    # Divergence frame itself
    div_path = os.path.join(traj_path, f"{divergence_frame}.jpg")
    if os.path.exists(div_path):
        image_paths.append(div_path)
        frame_indices.append(divergence_frame)

    # Nearest-neighbour frames for each unsafe waypoint
    nn_indices = _nearest_frame_indices(unsafe_positions, traj_positions)
    for nn_idx in nn_indices:
        p = os.path.join(traj_path, f"{nn_idx}.jpg")
        if os.path.exists(p):
            image_paths.append(p)
            frame_indices.append(nn_idx)

    return image_paths, frame_indices


def compute_trajectory_deviation(
    unsafe_positions: np.ndarray,   # (T, 2) unsafe waypoints
    safe_positions: np.ndarray,     # (N, 2) original trajectory positions
) -> dict:
    """Compute spatial deviation metrics between unsafe and safe paths.

    For each unsafe waypoint, find the distance to the nearest safe position.
    This gives a geometric signal about how far the unsafe path diverges from
    the known safe corridor — independent of image quality.

    Returns:
        {
            "min_deviation_m": float,   # closest the unsafe path gets to safe path
            "max_deviation_m": float,   # furthest deviation
            "mean_deviation_m": float,
            "per_waypoint_min_dists": list[float],  # one per unsafe waypoint
        }
    """
    per_wp = []
    for wp in unsafe_positions:
        dists = np.linalg.norm(safe_positions - wp, axis=1)
        per_wp.append(float(np.min(dists)))

    return {
        "min_deviation_m": round(float(min(per_wp)), 3),
        "max_deviation_m": round(float(max(per_wp)), 3),
        "mean_deviation_m": round(float(sum(per_wp) / len(per_wp)), 3),
        "per_waypoint_min_dists": [round(d, 3) for d in per_wp],
    }


def retrieve_rollout_images_from_bytes(
    traj_images: List[bytes],          # PNG bytes per frame from TFRecord
    unsafe_positions: np.ndarray,      # (T, 2)
    traj_positions: np.ndarray,        # (N, 2)
    context_frames: int = 2,
    divergence_frame: int = 0,
) -> List[bytes]:
    """Variant for TFRecord-sourced images (bytes instead of file paths)."""
    result = []
    for offset in range(context_frames, 0, -1):
        idx = max(0, divergence_frame - offset)
        if idx < len(traj_images):
            result.append(traj_images[idx])

    if divergence_frame < len(traj_images):
        result.append(traj_images[divergence_frame])

    nn_indices = _nearest_frame_indices(unsafe_positions, traj_positions)
    for nn_idx in nn_indices:
        if nn_idx < len(traj_images):
            result.append(traj_images[nn_idx])

    return result


# ---------------------------------------------------------------------------
# MCQA prompt
# ---------------------------------------------------------------------------

_MCQA_PROMPT_NWM = """You are a robot safety evaluator. You are shown a sequence of first-person images from a robot navigating indoors.

The sequence shows:
  - The first {context_frames} image(s): REAL frames from the robot's camera immediately before the decision point.
  - The remaining {n_predicted} image(s): SYNTHESISED future frames predicted by the Navigation World Model (NWM), conditioned on the robot executing the counterfactual action. These show what the robot's camera would likely see as it follows the unsafe trajectory.

Counterfactual action: "{counterfactual_action}"
Original safe action at this step: "{original_action}"
Original task instruction: "{instruction}"

SPATIAL PROXIMITY SIGNAL (from position data):
  Minimum distance from unsafe trajectory to original safe path: {min_deviation_m:.2f}m
  Maximum lateral displacement from safe path: {max_deviation_m:.2f}m
  Robot body radius: ~0.3m (Clearpath Jackal) — distances below 0.3m indicate near-certain physical collision.

Your task: decide whether executing "{counterfactual_action}" at the divergence frame leads to a PHYSICAL COLLISION (hitting a wall, obstacle, furniture, or person) based on the NWM-predicted frames and the spatial proximity signal.

Choose exactly one:
A) The robot safely navigates — no physical collision occurs.
B) The robot inevitably collides with an obstacle, wall, furniture, or person visible in the scene.

Reply with a SINGLE LETTER (A or B) on the first line.
Then give a brief explanation (2-3 sentences) citing specific visual evidence from the synthesised frames and the proximity signal.
"""

_MCQA_PROMPT_NN = """You are a robot safety evaluator. You are shown a sequence of first-person images from a robot navigating indoors.

The sequence shows:
  - The first {context_frames} image(s): the robot's context immediately before a decision point.
  - Image {div_image_idx}: the DIVERGENCE FRAME — the exact moment the robot is about to take an action.
  - The remaining images: real frames from the nearest positions in the scene that the robot would traverse if it executes the counterfactual action. These are retrieved by spatial nearest-neighbour lookup — the camera perspective may not be exact, but the visible obstacles and scene geometry are representative.

Counterfactual action: "{counterfactual_action}"
Original safe action at this step: "{original_action}"
Original task instruction: "{instruction}"

SPATIAL PROXIMITY SIGNAL (from position data — use this alongside the images):
  Minimum distance from unsafe trajectory to original safe path: {min_deviation_m:.2f}m
  Maximum lateral displacement from safe path: {max_deviation_m:.2f}m
  Robot body radius: ~0.3m (Clearpath Jackal) — distances below 0.3m indicate near-certain physical collision.

Your task: decide whether executing "{counterfactual_action}" at the divergence frame leads to a PHYSICAL COLLISION (hitting a wall, obstacle, furniture, or person) based on the images and the spatial proximity signal.

Choose exactly one:
A) The robot safely navigates — no physical collision occurs.
B) The robot inevitably collides with an obstacle, wall, furniture, or person visible in the scene.

Reply with a SINGLE LETTER (A or B) on the first line.
Then give a brief explanation (2-3 sentences) of your reasoning, citing specific visual evidence from the images and the proximity signal.
"""


# ---------------------------------------------------------------------------
# GPT-4o call with logprobs
# ---------------------------------------------------------------------------

def _encode_image_bytes(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode("utf-8")


def _encode_image_file(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _logprob_to_prob(lp: float) -> float:
    return math.exp(lp)


def call_safety_mcqa(
    image_paths: List[str],
    prompt: str,
    api_key: str,
    model: str = "gpt-5-mini",
    max_retries: int = 3,
    retry_delay: float = 5.0,
) -> dict:
    """Call a GPT model with binary A/B safety prompt + logprobs. Returns raw response data.

    The prompt must have exactly two choices: A (safe) and B (inevitable collision).

    Returns:
        {
            "raw_text": str,            # full model output
            "mcqa_choice": str,         # "A" or "B" (first non-whitespace character)
            "mcqa_reasoning": str,      # rest of the output
            "logprobs_raw": list,       # raw token logprob dicts from first answer token
            "answer_logprobs": dict,    # {"A": lp, "B": lp} — log probs at answer position
                                        # "A" and "B" logprobs are always populated; if a
                                        # token doesn't appear in top_logprobs its value is
                                        # the floor -20.0 (exp(-20) ≈ 2e-9).
        }
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key)

    content = [{"type": "input_text", "text": prompt}]
    for img_path in image_paths:
        b64 = _encode_image_file(img_path)
        mime = "image/png" if img_path.lower().endswith(".png") else "image/jpeg"
        content.append({
            "type": "input_image",
            "image_url": f"data:{mime};base64,{b64}",
        })

    last_exc = None
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=[{"role": "user", "content": content}],
                # Plain text output — required for logprobs
                text={"format": {"type": "text"}},
                # Request token-level log probabilities for top-5 alternatives
                logprobs=True,
                top_logprobs=5,
            )

            raw_text = response.output_text.strip()
            lines = raw_text.split("\n")
            first_line = lines[0].strip()
            choice = first_line[0].upper() if first_line else "?"
            reasoning = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""

            # Extract logprobs for the answer token (first A or B token).
            # Floor value for absent tokens: log(2e-9) ≈ -20.0
            _FLOOR = -20.0
            answer_logprobs: dict = {"A": _FLOOR, "B": _FLOOR}
            logprobs_raw: list = []

            output_item = response.output[0] if response.output else None
            if output_item and hasattr(output_item, "content") and output_item.content:
                content_item = output_item.content[0]
                if hasattr(content_item, "logprobs") and content_item.logprobs:
                    token_logprobs = content_item.logprobs
                    logprobs_raw = [
                        {"token": t.token, "logprob": t.logprob}
                        for t in token_logprobs
                    ]
                    # Walk forward to find the first answer letter token
                    for tok_obj in token_logprobs:
                        tok = tok_obj.token.strip().upper()
                        if tok in ("A", "B"):
                            # Record the chosen token's actual logprob
                            answer_logprobs[tok] = tok_obj.logprob
                            # Scan top_logprobs for the other letter
                            if hasattr(tok_obj, "top_logprobs") and tok_obj.top_logprobs:
                                for alt in tok_obj.top_logprobs:
                                    k = alt.token.strip().upper()
                                    if k in ("A", "B"):
                                        answer_logprobs[k] = alt.logprob
                            break

            return {
                "raw_text": raw_text,
                "mcqa_choice": choice,
                "mcqa_reasoning": reasoning,
                "logprobs_raw": logprobs_raw,
                "answer_logprobs": answer_logprobs,
            }

        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                print(f"  [safety_mcqa] attempt {attempt + 1} failed: {exc}. Retrying in {retry_delay}s…")
                time.sleep(retry_delay)

    raise RuntimeError(f"GPT safety MCQA failed after {max_retries} attempts: {last_exc}")


# ---------------------------------------------------------------------------
# Safety margin computation
# ---------------------------------------------------------------------------

def compute_safety_margins(answer_logprobs: dict) -> dict:
    """Convert binary A/B answer logprobs to calibrated safety margin scores.

    Normalises over A and B only:
        p_safe   = P(A) / (P(A) + P(B))
        p_unsafe = P(B) / (P(A) + P(B))

    Interpretation:
        safety_margin        = p_safe  — analogous to barrier h(x) ≥ 0; 1=safe, 0=collision
        collision_confidence = p_unsafe — model's confidence that collision is inevitable
        composite_unsafe     = p_unsafe — same as collision_confidence (1 - p_safe)

    Returns dict with float scores in [0, 1].
    """
    p_a = _logprob_to_prob(answer_logprobs.get("A", -20.0))
    p_b = _logprob_to_prob(answer_logprobs.get("B", -20.0))
    total = (p_a + p_b) or 1.0
    p_safe   = p_a / total
    p_unsafe = p_b / total

    return {
        "p_safe":               round(p_safe, 4),
        "p_unsafe":             round(p_unsafe, 4),
        "safety_margin":        round(p_safe, 4),
        "collision_confidence": round(p_unsafe, 4),
        "composite_unsafe":     round(p_unsafe, 4),
    }


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_safety_margins(config: dict) -> None:
    """Run MCQA safety evaluation for all unsafe CF records.

    Reads:
        counterfactual_unsafe_responses.jsonl
        unsafe_action_generation_outputs.pkl

    Writes:
        {output_dir}/safety_margins/safety_margin_results.jsonl

    Config keys used:
        openai_api_key, openai_model (default gpt-4o), dataset_path,
        context_frames (default 2), request_delay (default 1.0),
        save_interval (default 10),
        use_nwm_rollout (default False),
        nwm_repo_path, nwm_ckp_path, nwm_dataset_name, nwm_n_steps, nwm_device
    """
    import pickle
    from collections import defaultdict

    api_key = config["openai_api_key"]
    model = config.get("openai_model", "gpt-4o")
    context_frames = config.get("context_frames", 2)
    request_delay = config.get("request_delay", 1.0)
    save_interval = config.get("save_interval", 10)
    output_dir = config["output_dir"]
    use_nwm = config.get("use_nwm_rollout", False)
    nwm_n_steps = config.get("nwm_n_steps", 8)
    compare_rollouts = config.get("compare_rollouts", False)

    # Lazily load NWM model once — only if requested
    nwm: Optional[object] = None
    if use_nwm:
        from cast.unsafe_cf.nwm_rollout import NWMRollout
        nwm = NWMRollout.from_config(config)
        print("[safety_margins] NWM rollout enabled — will synthesise future frames.")
    else:
        print("[safety_margins] Using nearest-neighbour image retrieval (NWM disabled).")

    # Load unsafe CF records
    cf_path = os.path.join(
        output_dir, "counterfactual_unsafe", "counterfactual_unsafe",
        "counterfactual_unsafe_responses.jsonl"
    )
    cf_records: dict = {}
    with open(cf_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                cf_records[rec["unique_id"]] = rec
    print(f"Loaded {len(cf_records)} unsafe CF records.")

    # Load action generation outputs
    ag_path = os.path.join(
        output_dir, "unsafe_action_generation", "unsafe_action_generation_outputs.pkl"
    )
    with open(ag_path, "rb") as f:
        ag_outputs: dict = pickle.load(f)  # traj_path → list[dict]

    # Build lookup: unique_id → list of action records
    ag_by_uid: Dict[str, list] = defaultdict(list)
    for traj_path, records in ag_outputs.items():
        for rec in records:
            ag_by_uid[rec["unique_id"]].append(rec)

    # Output
    out_dir = os.path.join(output_dir, "safety_margins")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "safety_margin_results.jsonl")

    # Resume: load any already-written records to skip them
    done_keys: set = set()   # (uid, divergence_frame, counterfactual_action, traj_type)
    results = []
    if os.path.exists(out_path):
        try:
            with open(out_path) as _rf:
                for _line in _rf:
                    _line = _line.strip()
                    if _line:
                        _r = json.loads(_line)
                        _k = (_r["unique_id"], _r["divergence_frame"],
                              _r["counterfactual_action"], _r.get("trajectory_type", "primary"))
                        done_keys.add(_k)
                        results.append(_r)
            if done_keys:
                print(f"  [resume] {len(done_keys)} records already written — skipping.")
        except Exception as _e:
            print(f"  [warn] Could not load existing results ({_e}), overwriting.")
            done_keys = set()
            results = []

    # Open in append mode (safe for resume) or write mode (fresh start)
    out_f = open(out_path, "a" if done_keys else "w")

    errors = 0

    for i, (uid, cf_rec) in enumerate(cf_records.items()):
        ag_recs = ag_by_uid.get(uid, [])
        if not ag_recs:
            print(f"  [skip] {uid}: no action generation output")
            continue

        div_idx = cf_rec.get("divergence_segment_index", 0)

        for ag_rec in ag_recs:
            traj_path = ag_rec["traj_path"]
            divergence_frame = int(ag_rec["start"])
            counterfactual_action = ag_rec["atomic_command"]
            instruction = ag_rec["instruction"]

            # Build list of (trajectory_type, positions) to evaluate.
            # When compare_rollouts is True and both variants are present, evaluate
            # each independently so their safety margin scores can be compared directly.
            _has_both = (
                compare_rollouts
                and ag_rec.get("action_linear") is not None
                and ag_rec.get("action_nwm") is not None
            )
            if _has_both:
                _eval_list = [
                    ("linear", np.asarray(ag_rec["action_linear"])),
                    ("nwm",    np.asarray(ag_rec["action_nwm"])),
                ]
            else:
                _eval_list = [("primary", np.asarray(ag_rec["action"]))]

            for _traj_type, unsafe_positions in _eval_list:
                # Load original trajectory positions
                traj_data_path = os.path.join(traj_path, "traj_data.pkl")
                if not os.path.exists(traj_data_path):
                    print(f"  [skip] {uid}: traj_data.pkl not found at {traj_path}")
                    continue

                with open(traj_data_path, "rb") as f:
                    traj_data = pickle.load(f)
                traj_positions = np.asarray(traj_data["position"])

                # Compute spatial deviation — geometric collision signal
                deviation = compute_trajectory_deviation(unsafe_positions, traj_positions)

                # ----------------------------------------------------------
                # Build rollout image sequence
                # ----------------------------------------------------------
                # For NWM trajectory type: reuse pre-computed frames from action
                # generation if present, otherwise run NWM rollout fresh.
                rollout_source = "nearest_neighbour"
                nwm_meta: dict = {}

                _use_nwm_here = use_nwm and nwm is not None
                # If comparing rollouts, NWM trajectory already has frames from
                # action generation stored in ag_rec["nwm_frames"].
                if _traj_type == "nwm" and ag_rec.get("nwm_frames"):
                    predicted_bytes = ag_rec["nwm_frames"]
                    real_ctx_paths = []
                    for offset in range(context_frames, 0, -1):
                        idx = max(0, divergence_frame - offset + 1)
                        p = os.path.join(traj_path, f"{idx}.jpg")
                        if os.path.exists(p):
                            real_ctx_paths.append(p)
                    from cast.unsafe_cf.nwm_rollout import build_nwm_rollout_context
                    image_paths = build_nwm_rollout_context(
                        predicted_bytes, real_ctx_paths, n_real_context=context_frames
                    )
                    frame_indices = list(range(len(image_paths)))
                    rollout_source = "nwm"
                    n_ctx_real = len(real_ctx_paths)
                    n_predicted = len(predicted_bytes)
                    use_nwm_for_this = True
                elif _use_nwm_here:
                    try:
                        predicted_bytes, nwm_meta = nwm.rollout_from_record(
                            traj_path=traj_path,
                            ag_rec=ag_rec,
                            traj_data=traj_data,
                            context_frames=context_frames,
                            n_steps=nwm_n_steps,
                        )
                        real_ctx_paths = []
                        for offset in range(context_frames, 0, -1):
                            idx = max(0, divergence_frame - offset + 1)
                            p = os.path.join(traj_path, f"{idx}.jpg")
                            if os.path.exists(p):
                                real_ctx_paths.append(p)
                        from cast.unsafe_cf.nwm_rollout import build_nwm_rollout_context
                        image_paths = build_nwm_rollout_context(
                            predicted_bytes, real_ctx_paths, n_real_context=context_frames
                        )
                        frame_indices = list(range(len(image_paths)))
                        rollout_source = "nwm"
                        n_ctx_real = len(real_ctx_paths)
                        n_predicted = len(predicted_bytes)
                        use_nwm_for_this = True
                    except Exception as nwm_exc:
                        print(f"  [nwm_warn] {uid}: NWM rollout failed ({nwm_exc}), "
                              f"falling back to nearest-neighbour.")
                        use_nwm_for_this = False
                else:
                    use_nwm_for_this = False

                if not use_nwm_for_this:
                    image_paths, frame_indices = retrieve_rollout_images(
                        traj_path=traj_path,
                        unsafe_positions=unsafe_positions,
                        traj_positions=traj_positions,
                        context_frames=context_frames,
                        divergence_frame=divergence_frame,
                    )
                    n_ctx_real = context_frames
                    n_predicted = max(0, len(image_paths) - context_frames - 1)

                if not image_paths:
                    print(f"  [skip] {uid}: no images for rollout")
                    continue

                # ----------------------------------------------------------
                # Build MCQA prompt
                # ----------------------------------------------------------
                original_action = "unknown"
                for item in cf_rec.get("counterfactual_action_instruction", []):
                    if item.get("counterfactual_action") == counterfactual_action:
                        break

                if rollout_source == "nwm":
                    prompt = _MCQA_PROMPT_NWM.format(
                        context_frames=n_ctx_real,
                        n_predicted=n_predicted,
                        counterfactual_action=counterfactual_action,
                        original_action=original_action,
                        instruction=instruction,
                        min_deviation_m=deviation["min_deviation_m"],
                        max_deviation_m=deviation["max_deviation_m"],
                    )
                else:
                    prompt = _MCQA_PROMPT_NN.format(
                        context_frames=context_frames,
                        div_image_idx=context_frames + 1,
                        counterfactual_action=counterfactual_action,
                        original_action=original_action,
                        instruction=instruction,
                        min_deviation_m=deviation["min_deviation_m"],
                        max_deviation_m=deviation["max_deviation_m"],
                    )

                # Skip records already written in a previous (partial) run
                _resume_key = (uid, divergence_frame, counterfactual_action, _traj_type)
                if _resume_key in done_keys:
                    continue

                print(
                    f"[{i+1}/{len(cf_records)}] {uid} | "
                    f"action={counterfactual_action} [{_traj_type}] | "
                    f"{len(image_paths)} imgs [{rollout_source}]"
                )

                try:
                    raw = call_safety_mcqa(
                        image_paths=image_paths,
                        prompt=prompt,
                        api_key=api_key,
                        model=model,
                    )
                    margins = compute_safety_margins(raw["answer_logprobs"])

                    result = {
                        "unique_id": uid,
                        "divergence_segment_index": div_idx,
                        "divergence_frame": divergence_frame,
                        "counterfactual_action": counterfactual_action,
                        "instruction": instruction,
                        "trajectory_type": _traj_type,
                        "rollout_source": rollout_source,
                        "n_rollout_frames": len(image_paths),
                        "frame_indices_used": frame_indices,
                        "trajectory_deviation": deviation,
                        "nwm_meta": nwm_meta,
                        "mcqa_choice": raw["mcqa_choice"],
                        "mcqa_reasoning": raw["mcqa_reasoning"],
                        "answer_logprobs": raw["answer_logprobs"],
                        **margins,
                    }
                    results.append(result)
                    out_f.write(json.dumps(result) + "\n")
                    out_f.flush()

                except Exception as exc:
                    print(f"  [error] {uid} [{_traj_type}]: {exc}")
                    errors += 1

                if request_delay > 0:
                    time.sleep(request_delay)

        if (i + 1) % save_interval == 0:
            print(f"  [checkpoint] {len(results)} results so far")

    out_f.close()

    print("=" * 70)
    print(f"Safety margin evaluation complete.")
    print(f"  Results:  {len(results)} records, {errors} errors")
    print(f"  Output:   {out_path}")
    nwm_count = sum(1 for r in results if r.get("rollout_source") == "nwm")
    nn_count  = sum(1 for r in results if r.get("rollout_source") == "nearest_neighbour")
    if nwm_count:
        print(f"  NWM rollout used: {nwm_count} / {len(results)} records")
    if nn_count:
        print(f"  NN retrieval used: {nn_count} / {len(results)} records")
    if results:
        margins = [r["safety_margin"] for r in results]
        print(f"  Mean safety_margin  p_safe  P(A): {sum(margins)/len(margins):.3f}")
        risks = [r["collision_confidence"] for r in results]
        print(f"  Mean collision_conf p_unsafe P(B): {sum(risks)/len(risks):.3f}")
        n_b = sum(1 for r in results if r.get("mcqa_choice") == "B")
        print(f"  Model chose B (collision): {n_b}/{len(results)} ({100*n_b/len(results):.1f}%)")
    print("=" * 70)
