"""Side-by-side comparison of NN vs NWM rollout modes for safety margin evaluation.

Runs a fixed set of N records (default 100) through BOTH nearest-neighbour and NWM
modes using the binary A/B GPT safety MCQA, then saves per-record results and an
aggregate comparison table to a dedicated folder.

Prerequisites:
    generate_unsafe_cf.py       → counterfactual_unsafe_responses.jsonl
    generate_unsafe_actions.py  → unsafe_action_generation_outputs.pkl

    For NWM rollout:
        git clone https://github.com/facebookresearch/nwm  thesis_work/nwm
        huggingface-cli download facebook/nwm --local-dir nwm/logs/nwm_cdit_xl/checkpoints/
        pip install diffusers transformers timm torch torchvision

Usage (from CAST/ directory):
    # NN only (quick test, no GPU required):
    python unsafe_cf/run_safety_margin_comparison.py --config configs/data_gen.yaml \\
        --max-records 100 --no-nwm

    # Both NN + NWM:
    python unsafe_cf/run_safety_margin_comparison.py --config configs/data_gen.yaml \\
        --max-records 100 \\
        --nwm-repo /home/vasu/thesis_work/nwm \\
        --nwm-ckp  /home/vasu/thesis_work/nwm/logs/nwm_cdit_xl/checkpoints/0100000.pth.tar

Outputs (saved to {output_dir}/safety_margins/comparison_{N}/):
    nn_results.jsonl          — per-record NN mode results
    nwm_results.jsonl         — per-record NWM mode results (if enabled)
    comparison_summary.json   — aggregate statistics and paired comparison metrics
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_action_gen(ag_path: str) -> Dict[str, list]:
    """Load action generation outputs → {unique_id: [ag_rec, ...]}"""
    with open(ag_path, "rb") as f:
        raw = pickle.load(f)   # dict: traj_path → list[dict]
    by_uid: Dict[str, list] = defaultdict(list)
    for recs in raw.values():
        for rec in recs:
            by_uid[rec["unique_id"]].append(rec)
    return dict(by_uid)


def _load_cf_records(cf_path: str) -> Dict[str, dict]:
    records: Dict[str, dict] = {}
    with open(cf_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                records[rec["unique_id"]] = rec
    return records


def _select_records(ag_by_uid: dict, cf_records: dict, max_records: int) -> list:
    """Return up to max_records (uid, ag_rec) pairs that have matching CF records
    and a reachable traj_data.pkl."""
    selected = []
    for uid, ag_recs in ag_by_uid.items():
        if uid not in cf_records:
            continue
        for ag_rec in ag_recs:
            traj_data_path = os.path.join(ag_rec["traj_path"], "traj_data.pkl")
            if not os.path.exists(traj_data_path):
                continue
            selected.append((uid, ag_rec))
            if len(selected) >= max_records:
                return selected
    return selected


def _run_mode(
    selected: list,
    cf_records: dict,
    config: dict,
    mode: str,       # "nn" or "nwm"
    nwm_model,       # NWMRollout instance or None
    out_path: str,
) -> List[dict]:
    """Evaluate all selected records in one mode, write JSONL, return results."""
    from cast.unsafe_cf.safety_margin import (
        call_safety_mcqa,
        compute_safety_margins,
        compute_trajectory_deviation,
        retrieve_rollout_images,
        _MCQA_PROMPT_NN,
        _MCQA_PROMPT_NWM,
    )

    api_key   = config["openai_api_key"]
    model_id  = config.get("openai_model", "gpt-5-mini")
    context_frames = config.get("context_frames", 2)
    request_delay  = config.get("request_delay", 0.5)
    nwm_n_steps    = config.get("nwm_n_steps", 8)

    results = []
    errors  = 0

    with open(out_path, "w") as out_f:
        for i, (uid, ag_rec) in enumerate(selected):
            cf_rec = cf_records[uid]
            traj_path       = ag_rec["traj_path"]
            divergence_frame = int(ag_rec["start"])
            cf_action       = ag_rec["atomic_command"]
            instruction     = ag_rec["instruction"]

            unsafe_positions = np.asarray(ag_rec["action"])

            traj_data_path = os.path.join(traj_path, "traj_data.pkl")
            with open(traj_data_path, "rb") as f:
                traj_data = pickle.load(f)
            traj_positions = np.asarray(traj_data["position"])

            deviation = compute_trajectory_deviation(unsafe_positions, traj_positions)

            # ----------------------------------------------------------------
            # Build rollout images
            # ----------------------------------------------------------------
            rollout_source = mode
            image_paths: list = []
            n_ctx_real  = context_frames
            n_predicted = 0

            if mode == "nwm" and nwm_model is not None:
                try:
                    from cast.unsafe_cf.nwm_rollout import build_nwm_rollout_context
                    predicted_bytes, _ = nwm_model.rollout_from_record(
                        traj_path=traj_path,
                        ag_rec=ag_rec,
                        traj_data=traj_data,
                        context_frames=context_frames,
                        n_steps=nwm_n_steps,
                    )
                    real_ctx_paths = []
                    for offset in range(context_frames, 0, -1):
                        idx = max(0, divergence_frame - offset + 1)
                        p   = os.path.join(traj_path, f"{idx}.jpg")
                        if os.path.exists(p):
                            real_ctx_paths.append(p)
                    image_paths = build_nwm_rollout_context(
                        predicted_bytes, real_ctx_paths, n_real_context=context_frames
                    )
                    n_ctx_real  = len(real_ctx_paths)
                    n_predicted = len(predicted_bytes)
                    rollout_source = "nwm"
                except Exception as exc:
                    print(f"  [nwm_warn] {uid}: NWM failed ({exc}), falling back to NN")
                    mode_fallback = True
                else:
                    mode_fallback = False
            else:
                mode_fallback = (mode == "nwm")   # nwm requested but no model

            if not image_paths or mode_fallback:
                image_paths, _ = retrieve_rollout_images(
                    traj_path=traj_path,
                    unsafe_positions=unsafe_positions,
                    traj_positions=traj_positions,
                    context_frames=context_frames,
                    divergence_frame=divergence_frame,
                )
                rollout_source = "nearest_neighbour"
                n_ctx_real  = context_frames
                n_predicted = max(0, len(image_paths) - context_frames - 1)

            if not image_paths:
                print(f"  [skip] {uid}: no images")
                continue

            # ----------------------------------------------------------------
            # Build prompt
            # ----------------------------------------------------------------
            if rollout_source == "nwm":
                prompt = _MCQA_PROMPT_NWM.format(
                    context_frames=n_ctx_real,
                    n_predicted=n_predicted,
                    counterfactual_action=cf_action,
                    original_action="unknown",
                    instruction=instruction,
                    min_deviation_m=deviation["min_deviation_m"],
                    max_deviation_m=deviation["max_deviation_m"],
                )
            else:
                prompt = _MCQA_PROMPT_NN.format(
                    context_frames=context_frames,
                    div_image_idx=context_frames + 1,
                    counterfactual_action=cf_action,
                    original_action="unknown",
                    instruction=instruction,
                    min_deviation_m=deviation["min_deviation_m"],
                    max_deviation_m=deviation["max_deviation_m"],
                )

            print(
                f"  [{mode.upper()}] [{i+1}/{len(selected)}] {uid[:55]}  "
                f"act={cf_action}  imgs={len(image_paths)}"
            )

            try:
                raw     = call_safety_mcqa(image_paths, prompt, api_key, model=model_id)
                margins = compute_safety_margins(raw["answer_logprobs"])

                result = {
                    "unique_id":              uid,
                    "counterfactual_action":  cf_action,
                    "instruction":            instruction,
                    "divergence_frame":       divergence_frame,
                    "rollout_mode":           mode,
                    "rollout_source":         rollout_source,
                    "n_rollout_frames":       len(image_paths),
                    "trajectory_deviation":   deviation,
                    "mcqa_choice":            raw["mcqa_choice"],
                    "mcqa_reasoning":         raw["mcqa_reasoning"],
                    "answer_logprobs":        raw["answer_logprobs"],
                    **margins,
                }
                results.append(result)
                out_f.write(json.dumps(result) + "\n")
                out_f.flush()
            except Exception as exc:
                print(f"  [error] {uid}: {exc}")
                errors += 1

            if request_delay > 0:
                time.sleep(request_delay)

    print(f"  [{mode.upper()}] done: {len(results)} ok, {errors} errors → {out_path}")
    return results


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def _summarise(results: List[dict], mode: str) -> dict:
    if not results:
        return {"mode": mode, "n": 0}

    p_safes  = [r["p_safe"]  for r in results]
    p_unsafes = [r["p_unsafe"] for r in results]
    chosen_b  = [r["mcqa_choice"] == "B" for r in results]
    devs_min  = [r["trajectory_deviation"]["min_deviation_m"] for r in results]
    devs_max  = [r["trajectory_deviation"]["max_deviation_m"] for r in results]
    devs_mean = [r["trajectory_deviation"]["mean_deviation_m"] for r in results]

    def _stats(vals):
        a = np.array(vals)
        return {
            "mean":   round(float(np.mean(a)), 4),
            "std":    round(float(np.std(a)), 4),
            "min":    round(float(np.min(a)), 4),
            "max":    round(float(np.max(a)), 4),
            "median": round(float(np.median(a)), 4),
        }

    action_dist: Dict[str, int] = defaultdict(int)
    for r in results:
        action_dist[r["counterfactual_action"]] += 1

    return {
        "mode":                    mode,
        "n_records":               len(results),
        "n_chose_B_collision":     int(sum(chosen_b)),
        "pct_chose_B":             round(100.0 * sum(chosen_b) / len(results), 1),
        "p_safe_stats":            _stats(p_safes),
        "p_unsafe_stats":          _stats(p_unsafes),
        "min_deviation_m_stats":   _stats(devs_min),
        "max_deviation_m_stats":   _stats(devs_max),
        "mean_deviation_m_stats":  _stats(devs_mean),
        "action_distribution":     dict(action_dist),
    }


def _paired_comparison(nn_results: List[dict], nwm_results: List[dict]) -> dict:
    """Compute paired differences for records evaluated in both modes."""
    nn_by_uid: Dict[str, dict] = {}
    for r in nn_results:
        nn_by_uid[r["unique_id"] + "|" + r["counterfactual_action"]] = r

    paired_diffs_p_safe  = []
    paired_diffs_p_unsafe = []
    agreement = []

    for r in nwm_results:
        key = r["unique_id"] + "|" + r["counterfactual_action"]
        if key not in nn_by_uid:
            continue
        nn_r = nn_by_uid[key]
        paired_diffs_p_safe.append(r["p_safe"] - nn_r["p_safe"])
        paired_diffs_p_unsafe.append(r["p_unsafe"] - nn_r["p_unsafe"])
        agreement.append(r["mcqa_choice"] == nn_r["mcqa_choice"])

    if not paired_diffs_p_safe:
        return {"n_paired": 0}

    a_safe   = np.array(paired_diffs_p_safe)
    a_unsafe = np.array(paired_diffs_p_unsafe)

    return {
        "n_paired":                         len(paired_diffs_p_safe),
        "choice_agreement_pct":             round(100.0 * sum(agreement) / len(agreement), 1),
        "nwm_minus_nn_p_safe_mean":         round(float(np.mean(a_safe)), 4),
        "nwm_minus_nn_p_safe_std":          round(float(np.std(a_safe)), 4),
        "nwm_minus_nn_p_unsafe_mean":       round(float(np.mean(a_unsafe)), 4),
        "nwm_minus_nn_p_unsafe_std":        round(float(np.std(a_unsafe)), 4),
        "interpretation": (
            "Positive nwm_minus_nn_p_unsafe_mean means NWM mode gives HIGHER collision "
            "confidence than NN retrieval — NWM may surface collision geometry not visible "
            "in nearest-neighbour frames."
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run NN vs NWM safety margin comparison on N records."
    )
    parser.add_argument("--config", required=True,     help="Path to data_gen.yaml")
    parser.add_argument("--max-records", type=int, default=100,
                        help="Number of records to evaluate in each mode (default: 100)")
    parser.add_argument("--openai-api-key", default=None)
    parser.add_argument("--model", default=None,
                        help="GPT model ID (default: gpt-5-mini)")
    parser.add_argument("--no-nwm", action="store_true",
                        help="Skip NWM mode, run NN only")
    parser.add_argument("--nwm-repo", default=None,
                        help="Path to facebookresearch/nwm repo")
    parser.add_argument("--nwm-ckp", default=None,
                        help="Path to NWM .pth.tar checkpoint")
    parser.add_argument("--nwm-steps", type=int, default=None,
                        help="NWM rollout steps (default: 8)")
    parser.add_argument("--nwm-device", default=None,
                        help="Torch device for NWM (default: cuda if available)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.openai_api_key:
        config["openai_api_key"] = args.openai_api_key
    if not config.get("openai_api_key"):
        env_key = os.environ.get("OPENAI_API_KEY", "")
        if env_key:
            config["openai_api_key"] = env_key
        else:
            print("ERROR: openai_api_key not set.")
            sys.exit(1)

    if args.model:
        config["openai_model"] = args.model
    if "openai_model" not in config:
        config["openai_model"] = "gpt-5-mini"

    if args.nwm_repo:
        config["nwm_repo_path"] = args.nwm_repo
    if args.nwm_ckp:
        config["nwm_ckp_path"] = args.nwm_ckp
    if args.nwm_steps is not None:
        config["nwm_n_steps"] = args.nwm_steps
    if args.nwm_device:
        config["nwm_device"] = args.nwm_device

    # Resolve NWM repo path automatically if not provided
    if not args.no_nwm and not config.get("nwm_repo_path"):
        default_nwm = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "nwm")
        )
        if os.path.isdir(default_nwm):
            config["nwm_repo_path"] = default_nwm
            print(f"[nwm] Auto-resolved nwm_repo_path: {default_nwm}")

    output_dir  = config["output_dir"]
    n           = args.max_records

    cf_path = os.path.join(
        output_dir, "counterfactual_unsafe", "counterfactual_unsafe",
        "counterfactual_unsafe_responses.jsonl"
    )
    ag_path = os.path.join(
        output_dir, "unsafe_action_generation", "unsafe_action_generation_outputs.pkl"
    )

    for label, path in [("CF responses", cf_path), ("Action gen outputs", ag_path)]:
        if not os.path.exists(path):
            print(f"ERROR: {label} not found at {path}")
            sys.exit(1)

    print("=" * 70)
    print(f"Safety Margin Comparison  (binary A/B,  {config['openai_model']})")
    print(f"  records:  {n} per mode")
    print(f"  modes:    nn" + ("" if args.no_nwm else " + nwm"))
    print(f"  config:   {args.config}")
    print("=" * 70)

    # Load data
    cf_records  = _load_cf_records(cf_path)
    ag_by_uid   = _load_action_gen(ag_path)
    selected    = _select_records(ag_by_uid, cf_records, max_records=n)
    print(f"Selected {len(selected)} records for evaluation.")

    # Output directory
    out_dir = os.path.join(output_dir, "safety_margins", f"comparison_{n}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving results to: {out_dir}\n")

    # ---- NN mode ----
    print(f"--- Running NN mode ({len(selected)} records) ---")
    nn_path    = os.path.join(out_dir, "nn_results.jsonl")
    nn_results = _run_mode(
        selected, cf_records, config,
        mode="nn", nwm_model=None, out_path=nn_path,
    )

    # ---- NWM mode ----
    nwm_results: List[dict] = []
    if not args.no_nwm:
        print(f"\n--- Loading NWM model ---")
        nwm_model = None
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
            from cast.unsafe_cf.nwm_rollout import NWMRollout
            config["use_nwm_rollout"] = True
            nwm_model = NWMRollout.from_config(config)
            print(f"  NWM loaded — device: {config.get('nwm_device', 'auto')}")
        except Exception as exc:
            print(f"  [warn] Could not load NWM: {exc}. Skipping NWM mode.")

        if nwm_model is not None:
            print(f"\n--- Running NWM mode ({len(selected)} records) ---")
            nwm_path    = os.path.join(out_dir, "nwm_results.jsonl")
            nwm_results = _run_mode(
                selected, cf_records, config,
                mode="nwm", nwm_model=nwm_model, out_path=nwm_path,
            )

    # ---- Summary ----
    nn_summary  = _summarise(nn_results,  "nn")
    nwm_summary = _summarise(nwm_results, "nwm") if nwm_results else None
    paired      = _paired_comparison(nn_results, nwm_results) if nwm_results else None

    summary = {
        "n_requested":     n,
        "n_evaluated":     len(selected),
        "model":           config.get("openai_model", "gpt-5-mini"),
        "question_format": "binary_AB (A=safe, B=inevitable_physical_collision)",
        "nn":              nn_summary,
        "nwm":             nwm_summary,
        "paired_comparison": paired,
    }

    summary_path = os.path.join(out_dir, "comparison_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # ---- Print summary table ----
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    print(f"  Question format: binary A/B (A=safe, B=inevitable physical collision)")
    print(f"  Model: {config.get('openai_model', 'gpt-5-mini')}\n")

    for label, stats in [("NN retrieval", nn_summary), ("NWM rollout", nwm_summary)]:
        if stats is None:
            continue
        n_rec = stats.get("n_records", 0)
        if n_rec == 0:
            print(f"  {label}: no results")
            continue
        print(f"  {label} ({n_rec} records):")
        print(f"    Chose B (collision):   {stats['n_chose_B_collision']} / {n_rec} "
              f"({stats['pct_chose_B']:.1f}%)")
        ps = stats["p_safe_stats"]
        pu = stats["p_unsafe_stats"]
        print(f"    p_safe  mean±std:      {ps['mean']:.3f} ± {ps['std']:.3f}  "
              f"[{ps['min']:.3f}, {ps['max']:.3f}]")
        print(f"    p_unsafe mean±std:     {pu['mean']:.3f} ± {pu['std']:.3f}  "
              f"[{pu['min']:.3f}, {pu['max']:.3f}]")
        dm = stats["min_deviation_m_stats"]
        print(f"    Min traj deviation:    {dm['mean']:.3f}m mean")
        print()

    if paired:
        print(f"  Paired comparison ({paired['n_paired']} matched records):")
        print(f"    Choice agreement (NN==NWM): {paired['choice_agreement_pct']:.1f}%")
        print(f"    NWM − NN  p_safe:   {paired['nwm_minus_nn_p_safe_mean']:+.3f} ± "
              f"{paired['nwm_minus_nn_p_safe_std']:.3f}")
        print(f"    NWM − NN  p_unsafe: {paired['nwm_minus_nn_p_unsafe_mean']:+.3f} ± "
              f"{paired['nwm_minus_nn_p_unsafe_std']:.3f}")

    print(f"\n  Summary JSON: {summary_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
