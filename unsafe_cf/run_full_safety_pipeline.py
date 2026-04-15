"""Full safety pipeline orchestrator.

Primary flow (default):
    1. Prepare work list (uid, ag_rec, divergence info)
    2. NWM rollout (GPU, batched, saves nwm_frames_by_key.pkl)
    3. Submit GPT-NWM batch (NWM synthesised images, returns batch_ids)
    4. Poll GPT-NWM batch (blocks until done)
    5. Reconcile NWM + spatial → unified scores
    6. Save safety_pipeline_results.jsonl + summary.json

GPT-NN ablation (opt-in via --run-nn-ablation):
    Submits a parallel GPT batch using nearest-neighbour images from the
    *original* safe trajectory.  Results are stored as gpt_nn_safety_ablation
    and never contribute to the primary unified_safety_score.  Useful for
    comparing NN vs NWM evaluation quality in an offline analysis.

Usage (run from CAST/ directory):
    # Standard run (NWM primary):
    python unsafe_cf/run_full_safety_pipeline.py --config configs/data_gen.yaml \\
        --nwm-repo /home/vasu/thesis_work/nwm \\
        --nwm-ckp /home/vasu/thesis_work/nwm/logs/nwm_cdit_xl/checkpoints/0100000.pth.tar \\
        --output-tag v1

    # Skip NWM (geometry-only unified score):
    python unsafe_cf/run_full_safety_pipeline.py --config configs/data_gen.yaml --no-nwm

    # Also run NN ablation:
    python unsafe_cf/run_full_safety_pipeline.py --config configs/data_gen.yaml \\
        --run-nn-ablation --output-tag v1

    # Resume after NWM already ran:
    python unsafe_cf/run_full_safety_pipeline.py --config configs/data_gen.yaml \\
        --skip-nwm --skip-gpt-nwm

Output files (in {output_dir}/safety_margins/pipeline_{tag}/):
    nwm_frames_by_key.pkl
    nwm_batch_ids.txt
    nwm_results.jsonl
    nn_batch_ids.txt          (only if --run-nn-ablation)
    nn_results.jsonl          (only if --run-nn-ablation)
    safety_pipeline_results.jsonl
    summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tempfile
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_cf_records(cf_path: str) -> Dict[str, dict]:
    records: Dict[str, dict] = {}
    with open(cf_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                records[rec["unique_id"]] = rec
    return records


def _load_action_gen(ag_path: str) -> Dict[str, list]:
    with open(ag_path, "rb") as f:
        raw = pickle.load(f)   # traj_path → list[dict]
    by_uid: Dict[str, list] = defaultdict(list)
    for recs in raw.values():
        for rec in recs:
            by_uid[rec["unique_id"]].append(rec)
    return dict(by_uid)


def _write_ids(path: str, ids: list) -> None:
    with open(path, "w") as f:
        for bid in ids:
            f.write(bid + "\n")
    print(f"  Saved batch IDs → {path}")


def _read_ids(path: str) -> list:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def _load_jsonl(path: str) -> list:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _save_jsonl(path: str, records: list) -> None:
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Work-list preparation
# ---------------------------------------------------------------------------

def _prepare_work_list(
    cf_records: dict,
    ag_by_uid: dict,
    context_frames: int,
    max_records: Optional[int],
) -> list:
    """Build a list of work items for the pipeline.

    Each item is a dict with:
        uid, cf_rec, ag_rec, traj_path, divergence_frame, cf_action, instruction,
        unsafe_positions, traj_positions, image_paths_nn, deviation
    """
    from cast.unsafe_cf.safety_margin import retrieve_rollout_images, compute_trajectory_deviation

    work = []
    for uid, cf_rec in cf_records.items():
        ag_recs = ag_by_uid.get(uid, [])
        if not ag_recs:
            continue
        for ag_rec in ag_recs:
            traj_path = ag_rec["traj_path"]
            traj_data_path = os.path.join(traj_path, "traj_data.pkl")
            if not os.path.exists(traj_data_path):
                continue
            with open(traj_data_path, "rb") as f:
                traj_data = pickle.load(f)

            divergence_frame = int(ag_rec["start"])
            cf_action = ag_rec["atomic_command"]
            instruction = ag_rec["instruction"]
            unsafe_positions = np.asarray(ag_rec["action"])
            traj_positions = np.asarray(traj_data["position"])

            deviation = compute_trajectory_deviation(unsafe_positions, traj_positions)

            image_paths_nn, frame_indices_nn = retrieve_rollout_images(
                traj_path=traj_path,
                unsafe_positions=unsafe_positions,
                traj_positions=traj_positions,
                context_frames=context_frames,
                divergence_frame=divergence_frame,
            )

            if not image_paths_nn:
                continue

            work.append({
                "uid": uid,
                "cf_rec": cf_rec,
                "ag_rec": ag_rec,
                "traj_path": traj_path,
                "traj_data": traj_data,
                "divergence_frame": divergence_frame,
                "cf_action": cf_action,
                "instruction": instruction,
                "unsafe_positions": unsafe_positions,
                "traj_positions": traj_positions,
                "deviation": deviation,
                "image_paths_nn": image_paths_nn,
                "frame_indices_nn": frame_indices_nn,
            })

            if max_records is not None and len(work) >= max_records:
                return work

    return work


# ---------------------------------------------------------------------------
# Phase 2: Submit GPT-NN batch
# ---------------------------------------------------------------------------

def _submit_nn_batch(
    work: list,
    config: dict,
    out_dir: str,
    context_frames: int,
) -> list:
    """Build and submit GPT batch for NN-mode MCQA. Returns list of batch_ids."""
    from cast.unsafe_cf.safety_margin import _MCQA_PROMPT_NN
    from cast.unsafe_cf.safety_margin_batch import (
        build_safety_mcqa_batch_request,
        submit_batch,
    )

    model = config.get("openai_model", "gpt-5-mini")
    api_key = config["openai_api_key"]

    requests = []
    for item in work:
        uid = item["uid"]
        cf_action = item["cf_action"]
        frame_idx = item["divergence_frame"]
        deviation = item["deviation"]
        instruction = item["instruction"]
        image_paths = item["image_paths_nn"]
        n_nn_images = max(0, len(image_paths) - context_frames - 1)

        prompt = _MCQA_PROMPT_NN.format(
            context_frames=context_frames,
            div_image_idx=context_frames + 1,
            counterfactual_action=cf_action,
            original_action="unknown",
            instruction=instruction,
            min_deviation_m=deviation["min_deviation_m"],
            max_deviation_m=deviation["max_deviation_m"],
        )

        custom_id = f"{uid}|{frame_idx}|{cf_action}|nn"
        req = build_safety_mcqa_batch_request(
            custom_id=custom_id,
            image_paths=image_paths,
            prompt=prompt,
            model=model,
        )
        requests.append(req)

    print(f"  Submitting GPT-NN batch: {len(requests)} requests …")
    batch_ids = submit_batch(requests, api_key=api_key)
    ids_path = os.path.join(out_dir, "nn_batch_ids.txt")
    _write_ids(ids_path, batch_ids)
    return batch_ids


# ---------------------------------------------------------------------------
# Phase 3: NWM rollout
# ---------------------------------------------------------------------------

def _run_nwm_rollout(
    work: list,
    config: dict,
    out_dir: str,
    nwm_batch_size: int,
    nwm_n_steps: int,
    nwm_repo: Optional[str],
    nwm_ckp: Optional[str],
    ddim_steps: int,
    checkpoint_every: int = 100,
) -> Dict[str, list]:
    """Run NWM rollout for all work items. Returns dict key → list[bytes].

    Key format: "{uid}|{frame_idx}|{cf_action}"

    Checkpointing: saves nwm_frames_by_key_partial.pkl every checkpoint_every
    records so an interrupted run can resume. On startup loads any existing
    partial file and skips already-done keys.
    """
    from cast.unsafe_cf.nwm_rollout import NWMRollout, waypoints_to_nwm_deltas

    if nwm_repo:
        config["nwm_repo_path"] = nwm_repo
    if nwm_ckp:
        config["nwm_ckp_path"] = nwm_ckp
    config["nwm_ddim_steps"] = ddim_steps

    partial_pkl = os.path.join(out_dir, "nwm_frames_by_key_partial.pkl")
    final_pkl   = os.path.join(out_dir, "nwm_frames_by_key.pkl")

    # Load existing partial checkpoint → skip already-done keys
    nwm_frames_by_key: Dict[str, list] = {}
    if os.path.exists(partial_pkl):
        try:
            with open(partial_pkl, "rb") as f:
                nwm_frames_by_key = pickle.load(f)
            print(f"  Resuming NWM rollout: {len(nwm_frames_by_key)} keys already done.")
        except Exception as e:
            print(f"  [warn] Could not load partial NWM checkpoint ({e}), starting fresh.")
            nwm_frames_by_key = {}

    done_keys = set(nwm_frames_by_key.keys())

    nwm = NWMRollout.from_config(config)

    # Build per-item (key, record) pairs, skipping done keys
    all_pairs: list = []   # (key, record_dict | None)
    for item in work:
        uid            = item["uid"]
        ag_rec         = item["ag_rec"]
        traj_data      = item["traj_data"]
        traj_path      = item["traj_path"]
        divergence_frame = item["divergence_frame"]
        cf_action      = item["cf_action"]
        key = f"{uid}|{divergence_frame}|{cf_action}"

        if key in done_keys:
            continue   # already computed in a previous partial run

        unsafe_positions = np.asarray(ag_rec["action"], dtype=np.float64)
        positions = np.asarray(traj_data["position"], dtype=np.float64)
        yaws      = np.asarray(traj_data["yaw"], dtype=np.float64)
        start_pos = positions[divergence_frame]
        start_yaw = float(yaws[divergence_frame])

        deltas = waypoints_to_nwm_deltas(
            unsafe_positions, start_pos, start_yaw, nwm.dataset_name
        )

        ctx_paths = []
        for offset in range(4, 0, -1):
            idx = max(0, divergence_frame - offset + 1)
            p   = os.path.join(traj_path, f"{idx}.jpg")
            if os.path.exists(p):
                ctx_paths.append(p)
        div_path = os.path.join(traj_path, f"{divergence_frame}.jpg")
        if os.path.exists(div_path):
            ctx_paths.append(div_path)

        if not ctx_paths:
            all_pairs.append((key, None))
            continue

        all_pairs.append((key, {"context_image_inputs": ctx_paths, "deltas": deltas}))

    valid_pairs = [(k, r) for k, r in all_pairs if r is not None]
    print(f"  NWM rollout: {len(valid_pairs)} to process "
          f"({len(done_keys)} already done, {len(all_pairs) - len(valid_pairs)} skipped/no-image) "
          f"| batch={nwm_batch_size}, ddim={ddim_steps}, n_steps={nwm_n_steps}")

    t0 = time.time()
    n_done_this_run = 0

    # Process in outer chunks of checkpoint_every → save partial after each chunk
    for chunk_start in range(0, len(valid_pairs), checkpoint_every):
        chunk = valid_pairs[chunk_start: chunk_start + checkpoint_every]
        chunk_keys    = [k for k, _ in chunk]
        chunk_records = [r for _, r in chunk]

        chunk_frames = nwm.rollout_batch(
            chunk_records, n_steps=nwm_n_steps, batch_size=nwm_batch_size
        )

        for key, frames in zip(chunk_keys, chunk_frames):
            nwm_frames_by_key[key] = frames if frames else []
        n_done_this_run += len(chunk)

        # Save partial checkpoint
        with open(partial_pkl, "wb") as f:
            pickle.dump(nwm_frames_by_key, f)

        elapsed = time.time() - t0
        rate = n_done_this_run / elapsed * 60
        total_done = len(done_keys) + n_done_this_run
        total_all  = len(done_keys) + len(valid_pairs)
        eta = (total_all - total_done) / (n_done_this_run / elapsed + 1e-6)
        print(f"  [nwm ckpt] {total_done}/{total_all}  "
              f"rate={rate:.0f}/min  ETA={eta/60:.1f}min  → {partial_pkl}")

    elapsed = time.time() - t0
    print(f"  NWM rollout complete: {n_done_this_run} new records in {elapsed:.1f}s")

    # Promote partial → final, remove partial
    with open(final_pkl, "wb") as f:
        pickle.dump(nwm_frames_by_key, f)
    if os.path.exists(partial_pkl):
        os.remove(partial_pkl)
    print(f"  Saved NWM frames → {final_pkl}")

    return nwm_frames_by_key


# ---------------------------------------------------------------------------
# Phase 4: Submit GPT-NWM batch
# ---------------------------------------------------------------------------

def _submit_nwm_batch(
    work: list,
    nwm_frames_by_key: Dict[str, list],
    config: dict,
    out_dir: str,
    context_frames: int,
) -> list:
    """Write NWM frames to temp files, build requests, submit batch."""
    from cast.unsafe_cf.safety_margin import _MCQA_PROMPT_NWM
    from cast.unsafe_cf.safety_margin_batch import (
        build_safety_mcqa_batch_request,
        submit_batch,
    )
    from cast.unsafe_cf.nwm_rollout import build_nwm_rollout_context

    model = config.get("openai_model", "gpt-5-mini")
    api_key = config["openai_api_key"]

    # We'll write all NWM frames to one shared temp dir (cleaned up at process exit)
    tmp_dir = tempfile.mkdtemp(prefix="nwm_batch_")

    requests = []
    for item in work:
        uid = item["uid"]
        cf_action = item["cf_action"]
        frame_idx = item["divergence_frame"]
        traj_path = item["traj_path"]
        deviation = item["deviation"]
        instruction = item["instruction"]

        key = f"{uid}|{frame_idx}|{cf_action}"
        predicted_bytes = nwm_frames_by_key.get(key, [])
        if not predicted_bytes:
            continue

        # Gather real context paths
        real_ctx_paths = []
        for offset in range(context_frames, 0, -1):
            idx = max(0, frame_idx - offset + 1)
            p = os.path.join(traj_path, f"{idx}.jpg")
            if os.path.exists(p):
                real_ctx_paths.append(p)

        # Write NWM frames to temp files
        nwm_tmp_paths = []
        safe_key = key.replace("|", "_").replace("/", "_")
        for i, jpeg_bytes in enumerate(predicted_bytes):
            p = os.path.join(tmp_dir, f"{safe_key}_{i:03d}.jpg")
            with open(p, "wb") as f:
                f.write(jpeg_bytes)
            nwm_tmp_paths.append(p)

        image_paths = list(real_ctx_paths[-context_frames:]) + nwm_tmp_paths
        n_ctx_real = len(real_ctx_paths[-context_frames:])
        n_predicted = len(nwm_tmp_paths)

        prompt = _MCQA_PROMPT_NWM.format(
            context_frames=n_ctx_real,
            n_predicted=n_predicted,
            counterfactual_action=cf_action,
            original_action="unknown",
            instruction=instruction,
            min_deviation_m=deviation["min_deviation_m"],
            max_deviation_m=deviation["max_deviation_m"],
        )

        custom_id = f"{uid}|{frame_idx}|{cf_action}|nwm"
        req = build_safety_mcqa_batch_request(
            custom_id=custom_id,
            image_paths=image_paths,
            prompt=prompt,
            model=model,
        )
        requests.append(req)

    print(f"  Submitting GPT-NWM batch: {len(requests)} requests …")
    if not requests:
        print("  No NWM requests to submit.")
        return []

    batch_ids = submit_batch(requests, api_key=api_key)
    ids_path = os.path.join(out_dir, "nwm_batch_ids.txt")
    _write_ids(ids_path, batch_ids)
    return batch_ids


# ---------------------------------------------------------------------------
# Phase 5: Poll batches
# ---------------------------------------------------------------------------

def _poll_all(nwm_batch_ids: list, api_key: str, nn_batch_ids: Optional[list] = None) -> None:
    from cast.unsafe_cf.counterfactual_openai import poll_batch

    all_ids = (nn_batch_ids or []) + nwm_batch_ids
    if not all_ids:
        return
    print(f"  Polling {len(all_ids)} batch(es) …")
    poll_batch(all_ids, api_key=api_key)


# ---------------------------------------------------------------------------
# Phase 6: Reconcile results
# ---------------------------------------------------------------------------

def _reconcile(
    work: list,
    nwm_raw: dict,
    out_dir: str,
    nn_raw: Optional[dict] = None,
) -> list:
    """Combine NWM + spatial → unified scores (GPT-NN stored as ablation only).

    Primary unified score = 0.70 * gpt_nwm_safety + 0.30 * spatial_safety.
    If NWM result is absent for a record, unified falls back to spatial_safety.
    GPT-NN result (when available) is stored as gpt_nn_safety_ablation and
    mcqa_choice_nn / p_safe_nn — it never contributes to unified_safety_score.

    Writes results incrementally to safety_pipeline_results.jsonl (one line per
    record, flushed immediately). Skips records already present (resume support).
    """
    from cast.unsafe_cf.safety_margin_batch import compute_unified_safety_score

    out_path = os.path.join(out_dir, "safety_pipeline_results.jsonl")

    # Load already-written records to support resume
    done_keys: set = set()
    pipeline_results: list = []
    if os.path.exists(out_path):
        try:
            existing = _load_jsonl(out_path)
            for r in existing:
                k = f"{r['unique_id']}|{r['divergence_frame']}|{r['counterfactual_action']}"
                done_keys.add(k)
                pipeline_results.append(r)
            if done_keys:
                print(f"  [reconcile] Resuming: {len(done_keys)} records already written.")
        except Exception as e:
            print(f"  [warn] Could not load existing results ({e}), overwriting.")
            done_keys = set()
            pipeline_results = []

    out_f = open(out_path, "a")  # append mode — safe for resume
    new_count = 0

    for item in work:
        uid         = item["uid"]
        cf_action   = item["cf_action"]
        frame_idx   = item["divergence_frame"]
        deviation   = item["deviation"]
        instruction = item["instruction"]
        traj_path   = item["traj_path"]

        item_key = f"{uid}|{frame_idx}|{cf_action}"
        if item_key in done_keys:
            continue  # already written in a previous (partial) run

        nwm_key = f"{uid}|{frame_idx}|{cf_action}|nwm"
        nn_key  = f"{uid}|{frame_idx}|{cf_action}|nn"

        nwm_result = nwm_raw.get(nwm_key, None)
        nn_result  = (nn_raw or {}).get(nn_key, None)

        unified = compute_unified_safety_score(
            nwm=nwm_result,
            spatial=deviation,
            nn=nn_result,
        )

        record = {
            "unique_id": uid,
            "counterfactual_action": cf_action,
            "divergence_frame": frame_idx,
            "instruction": instruction,
            "traj_path": traj_path,
            "trajectory_deviation": deviation,
            # NWM GPT results (primary)
            "mcqa_choice_nwm":     nwm_result.get("mcqa_choice")     if nwm_result else None,
            "mcqa_reasoning_nwm":  nwm_result.get("mcqa_reasoning")  if nwm_result else None,
            "answer_logprobs_nwm": nwm_result.get("answer_logprobs") if nwm_result else None,
            "p_safe_nwm":          nwm_result.get("p_safe")          if nwm_result else None,
            "p_unsafe_nwm":        nwm_result.get("p_unsafe")        if nwm_result else None,
            # NN GPT results (ablation — not in unified score)
            "mcqa_choice_nn":      nn_result.get("mcqa_choice")      if nn_result else None,
            "mcqa_reasoning_nn":   nn_result.get("mcqa_reasoning")   if nn_result else None,
            "answer_logprobs_nn":  nn_result.get("answer_logprobs")  if nn_result else None,
            "p_safe_nn":           nn_result.get("p_safe")           if nn_result else None,
            "p_unsafe_nn":         nn_result.get("p_unsafe")         if nn_result else None,
            # Unified scores
            **unified,
        }
        pipeline_results.append(record)
        out_f.write(json.dumps(record) + "\n")
        out_f.flush()
        new_count += 1

    out_f.close()
    print(f"  Saved {new_count} new + {len(done_keys)} prev = "
          f"{len(pipeline_results)} total results → {out_path}")
    return pipeline_results


# ---------------------------------------------------------------------------
# Phase 7: Summary
# ---------------------------------------------------------------------------

def _save_summary(pipeline_results: list, out_dir: str, config: dict) -> None:
    if not pipeline_results:
        summary = {"n_records": 0}
    else:
        unified_scores  = [r["unified_safety_score"] for r in pipeline_results]
        collision_risks = [r["unified_collision_risk"] for r in pipeline_results]
        p_safe_nwm = [r["p_safe_nwm"] for r in pipeline_results if r.get("p_safe_nwm") is not None]
        p_safe_nn  = [r["p_safe_nn"]  for r in pipeline_results if r.get("p_safe_nn")  is not None]
        spatial_s  = [r["spatial_safety"] for r in pipeline_results]

        def _stats(vals):
            a = np.array(vals)
            return {
                "mean":   round(float(np.mean(a)), 4),
                "std":    round(float(np.std(a)), 4),
                "median": round(float(np.median(a)), 4),
                "min":    round(float(np.min(a)), 4),
                "max":    round(float(np.max(a)), 4),
            }

        n_chose_b_nwm = sum(1 for r in pipeline_results if r.get("mcqa_choice_nwm") == "B")
        n_chose_b_nn  = sum(1 for r in pipeline_results if r.get("mcqa_choice_nn") == "B")
        n_nwm = sum(1 for r in pipeline_results if r.get("p_safe_nwm") is not None)
        n_nn  = sum(1 for r in pipeline_results if r.get("p_safe_nn")  is not None)

        summary = {
            "n_records":   len(pipeline_results),
            "n_with_nwm":  n_nwm,
            "n_with_nn_ablation": n_nn,
            "model": config.get("openai_model", "gpt-5-mini"),
            # Primary NWM signal
            "n_chose_B_nwm":    n_chose_b_nwm,
            "pct_chose_B_nwm":  round(100.0 * n_chose_b_nwm / n_nwm, 1) if n_nwm else None,
            "gpt_nwm_safety":   _stats(p_safe_nwm) if p_safe_nwm else None,
            # Unified score (NWM + spatial)
            "unified_safety_score":  _stats(unified_scores),
            "unified_collision_risk": _stats(collision_risks),
            "spatial_safety": _stats(spatial_s),
            # NN ablation (stored separately)
            "nn_ablation": {
                "n_chose_B_nn":   n_chose_b_nn,
                "pct_chose_B_nn": round(100.0 * n_chose_b_nn / n_nn, 1) if n_nn else None,
                "gpt_nn_safety_ablation": _stats(p_safe_nn) if p_safe_nn else None,
            },
        }

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved summary → {summary_path}")

    # Print highlights
    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)
    n = summary.get("n_records", 0)
    print(f"  Records evaluated:     {n}")
    if n:
        u = summary["unified_safety_score"]
        print(f"  Unified safety score:  {u['mean']:.3f} ± {u['std']:.3f}  "
              f"(median {u['median']:.3f})  [NWM 70% + spatial 30%]")
        c = summary["unified_collision_risk"]
        print(f"  Unified collision risk:{c['mean']:.3f} ± {c['std']:.3f}")
        n_nwm = summary.get("n_with_nwm", 0)
        if n_nwm:
            print(f"  GPT-NWM chose B (collision): "
                  f"{summary['n_chose_B_nwm']}/{n_nwm} "
                  f"({summary['pct_chose_B_nwm']:.1f}%)")
        nn_abl = summary.get("nn_ablation", {})
        n_nn = summary.get("n_with_nn_ablation", 0)
        if n_nn:
            print(f"  GPT-NN ablation chose B: "
                  f"{nn_abl['n_chose_B_nn']}/{n_nn} ({nn_abl['pct_chose_B_nn']:.1f}%)")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Full safety evaluation pipeline (NWM-primary + spatial unified score)."
    )
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    parser.add_argument("--openai-api-key", default=None, help="Override openai_api_key")
    parser.add_argument("--max-records", type=int, default=None,
                        help="Limit number of records processed (default: all)")
    parser.add_argument("--no-nwm", action="store_true",
                        help="Skip NWM rollout entirely; unified score = spatial only")
    parser.add_argument("--nwm-batch-size", type=int, default=8,
                        help="Records per NWM GPU batch (default: 8)")
    parser.add_argument("--nwm-ddim-steps", type=int, default=50,
                        help="DDIM denoising steps for NWM (default: 50)")
    parser.add_argument("--nwm-repo", default=None,
                        help="Path to facebookresearch/nwm repo")
    parser.add_argument("--nwm-ckp", default=None,
                        help="Path to NWM .pth.tar checkpoint")
    parser.add_argument("--output-tag", default="v1",
                        help="Tag appended to output dir name (default: v1)")
    parser.add_argument("--run-nn-ablation", action="store_true",
                        help="Also run GPT-NN batch (nearest-neighbour images) as an ablation. "
                             "Results stored as gpt_nn_safety_ablation; NOT included in "
                             "unified_safety_score.")
    parser.add_argument("--skip-gpt-nn", action="store_true",
                        help="(ablation) Skip NN batch submission; load nn_batch_ids.txt")
    parser.add_argument("--skip-nwm", action="store_true",
                        help="Skip NWM rollout; load nwm_frames_by_key.pkl from output dir")
    parser.add_argument("--skip-gpt-nwm", action="store_true",
                        help="Skip NWM batch submission; load nwm_batch_ids.txt from output dir")
    parser.add_argument("--nwm-checkpoint-every", type=int, default=100,
                        help="Save NWM partial checkpoint every N records (default: 100). "
                             "Safe to kill and resume between checkpoints.")

    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # API key
    if args.openai_api_key:
        config["openai_api_key"] = args.openai_api_key
    if not config.get("openai_api_key"):
        env_key = os.environ.get("OPENAI_API_KEY", "")
        if env_key:
            config["openai_api_key"] = env_key
        else:
            print("ERROR: openai_api_key not set.")
            sys.exit(1)

    output_dir = config["output_dir"]
    context_frames = config.get("context_frames", 2)
    nwm_n_steps = config.get("nwm_n_steps", 8)

    out_dir = os.path.join(output_dir, "safety_margins", f"pipeline_{args.output_tag}")
    os.makedirs(out_dir, exist_ok=True)

    # CF path — try both save locations (generate_unsafe_cf.py can write to either)
    _cf_candidates = [
        os.path.join(output_dir, "counterfactual_unsafe", "counterfactual_unsafe",
                     "counterfactual_unsafe_responses.jsonl"),
        os.path.join(output_dir, "counterfactual", "counterfactual_unsafe",
                     "counterfactual_unsafe_responses.jsonl"),
    ]
    cf_path = next((p for p in _cf_candidates if os.path.exists(p)), None)
    if not cf_path:
        print("ERROR: counterfactual_unsafe_responses.jsonl not found. Checked:")
        for p in _cf_candidates:
            print(f"  {p}")
        sys.exit(1)

    ag_path = os.path.join(
        output_dir, "unsafe_action_generation",
        "unsafe_action_generation_outputs.pkl"
    )
    if not os.path.exists(ag_path):
        print(f"ERROR: Action gen outputs not found at {ag_path}")
        sys.exit(1)

    print("=" * 70)
    print("Full Safety Pipeline  [NWM-primary]")
    print(f"  config:        {args.config}")
    print(f"  output_dir:    {out_dir}")
    print(f"  model:         {config.get('openai_model', 'gpt-5-mini')}")
    print(f"  max_records:   {args.max_records or 'all'}")
    print(f"  nwm:           {'disabled (spatial-only fallback)' if args.no_nwm else 'enabled'}")
    if not args.no_nwm:
        print(f"  nwm_batch:     {args.nwm_batch_size}")
        print(f"  ddim_steps:    {args.nwm_ddim_steps}")
    print(f"  nn_ablation:   {'yes' if args.run_nn_ablation else 'no'}")
    print("=" * 70)

    # ----------------------------------------------------------------
    # Phase 1: Load data and prepare work list
    # ----------------------------------------------------------------
    print("\n[Phase 1] Preparing work list …")
    cf_records = _load_cf_records(cf_path)
    ag_by_uid  = _load_action_gen(ag_path)
    print(f"  CF records: {len(cf_records)}  |  AG records: {sum(len(v) for v in ag_by_uid.values())}")

    work = _prepare_work_list(
        cf_records, ag_by_uid, context_frames, max_records=args.max_records
    )
    print(f"  Work items: {len(work)}")

    if not work:
        print("ERROR: No valid work items found. Check CF + action gen outputs.")
        sys.exit(1)

    # ----------------------------------------------------------------
    # Phase 2: NWM rollout (primary)
    # ----------------------------------------------------------------
    nwm_frames_by_key: Dict[str, list] = {}

    if not args.no_nwm:
        nwm_pkl_path = os.path.join(out_dir, "nwm_frames_by_key.pkl")
        if args.skip_nwm and os.path.exists(nwm_pkl_path):
            print(f"\n[Phase 2] Loading existing NWM frames from {nwm_pkl_path}")
            with open(nwm_pkl_path, "rb") as f:
                nwm_frames_by_key = pickle.load(f)
            print(f"  Loaded {len(nwm_frames_by_key)} NWM rollout keys")
        else:
            print("\n[Phase 2] Running NWM rollout …")
            try:
                nwm_frames_by_key = _run_nwm_rollout(
                    work=work,
                    config=config,
                    out_dir=out_dir,
                    nwm_batch_size=args.nwm_batch_size,
                    nwm_n_steps=nwm_n_steps,
                    nwm_repo=args.nwm_repo,
                    nwm_ckp=args.nwm_ckp,
                    ddim_steps=args.nwm_ddim_steps,
                    checkpoint_every=args.nwm_checkpoint_every,
                )
            except Exception as exc:
                print(f"  [warn] NWM rollout failed: {exc}. Continuing without NWM.")
                nwm_frames_by_key = {}
    else:
        print("\n[Phase 2] Skipping NWM rollout (--no-nwm)")

    # ----------------------------------------------------------------
    # Phase 3: Submit GPT-NWM batch (primary)
    # ----------------------------------------------------------------
    nwm_batch_ids: list = []
    if nwm_frames_by_key:
        nwm_ids_path = os.path.join(out_dir, "nwm_batch_ids.txt")
        if args.skip_gpt_nwm and os.path.exists(nwm_ids_path):
            print(f"\n[Phase 3] Loading existing NWM batch IDs from {nwm_ids_path}")
            nwm_batch_ids = _read_ids(nwm_ids_path)
        else:
            print("\n[Phase 3] Submitting GPT-NWM batch …")
            nwm_batch_ids = _submit_nwm_batch(
                work, nwm_frames_by_key, config, out_dir, context_frames
            )
    else:
        print("\n[Phase 3] No NWM frames available — skipping GPT-NWM batch")

    # ----------------------------------------------------------------
    # Phase 4 (optional): Submit GPT-NN ablation batch
    # ----------------------------------------------------------------
    nn_batch_ids: list = []
    if args.run_nn_ablation:
        nn_ids_path = os.path.join(out_dir, "nn_batch_ids.txt")
        if args.skip_gpt_nn and os.path.exists(nn_ids_path):
            print(f"\n[Phase 4/ablation] Loading existing NN batch IDs from {nn_ids_path}")
            nn_batch_ids = _read_ids(nn_ids_path)
        else:
            print("\n[Phase 4/ablation] Submitting GPT-NN ablation batch …")
            nn_batch_ids = _submit_nn_batch(work, config, out_dir, context_frames)
        print(f"  NN batch IDs: {nn_batch_ids}")
    else:
        print("\n[Phase 4/ablation] Skipping GPT-NN (use --run-nn-ablation to enable)")

    # ----------------------------------------------------------------
    # Phase 5: Poll batches
    # ----------------------------------------------------------------
    print("\n[Phase 5] Polling GPT batches …")
    _poll_all(nwm_batch_ids, api_key=config["openai_api_key"],
              nn_batch_ids=nn_batch_ids if nn_batch_ids else None)

    # ----------------------------------------------------------------
    # Collect results
    # ----------------------------------------------------------------
    from cast.unsafe_cf.safety_margin_batch import collect_safety_batch_results

    nwm_raw: dict = {}
    if nwm_batch_ids:
        print("\n[Collect] Downloading NWM batch results …")
        nwm_raw = collect_safety_batch_results(nwm_batch_ids, api_key=config["openai_api_key"])
        nwm_out = os.path.join(out_dir, "nwm_results.jsonl")
        _save_jsonl(nwm_out, [{"custom_id": k, **v} for k, v in nwm_raw.items()])
        print(f"  Saved {len(nwm_raw)} NWM results → {nwm_out}")

    nn_raw: dict = {}
    if nn_batch_ids:
        print("[Collect] Downloading NN ablation batch results …")
        nn_raw = collect_safety_batch_results(nn_batch_ids, api_key=config["openai_api_key"])
        nn_out = os.path.join(out_dir, "nn_results.jsonl")
        _save_jsonl(nn_out, [{"custom_id": k, **v} for k, v in nn_raw.items()])
        print(f"  Saved {len(nn_raw)} NN ablation results → {nn_out}")

    # ----------------------------------------------------------------
    # Phase 6: Reconcile
    # ----------------------------------------------------------------
    print("\n[Phase 6] Computing unified safety scores …")
    pipeline_results = _reconcile(
        work, nwm_raw, out_dir, nn_raw=nn_raw if nn_raw else None
    )

    # ----------------------------------------------------------------
    # Phase 7: Summary
    # ----------------------------------------------------------------
    print("\n[Phase 7] Saving summary …")
    _save_summary(pipeline_results, out_dir, config)

    print(f"\nDone. All outputs in: {out_dir}")


if __name__ == "__main__":
    main()
