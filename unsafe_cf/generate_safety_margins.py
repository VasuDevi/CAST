"""Entry point for GPT-4o MCQA safety margin evaluation.

For each unsafe CF record, obtains a rollout image sequence (via NWM world
model synthesis or nearest-neighbour position lookup), sends the frames to
GPT-4o with a 4-choice safety question, and records the token log
probabilities as a calibrated safety margin score.

Prerequisites:
    generate_unsafe_cf.py      — produces counterfactual_unsafe_responses.jsonl
    generate_unsafe_actions.py — produces unsafe_action_generation_outputs.pkl

    For NWM rollout (--use-nwm):
        git clone https://github.com/facebookresearch/nwm  (already at thesis_work/nwm)
        huggingface-cli download facebook/nwm \\
            --local-dir nwm/logs/nwm_cdit_xl/checkpoints/
        pip install diffusers transformers timm torch torchvision

Usage (run from CAST/ directory):
    # Standard nearest-neighbour retrieval (no GPU required):
    python unsafe_cf/generate_safety_margins.py --config configs/data_gen.yaml

    # NWM world-model rollout (GPU recommended):
    python unsafe_cf/generate_safety_margins.py --config configs/data_gen.yaml \\
        --use-nwm \\
        --nwm-repo /home/vasu/thesis_work/nwm \\
        --nwm-ckp  /home/vasu/thesis_work/nwm/logs/nwm_cdit_xl/checkpoints/0100000.pth.tar

    # Or set use_nwm_rollout: true and nwm_repo_path in data_gen.yaml.

Output:
    {output_dir}/safety_margins/safety_margin_results.jsonl

Each record contains:
    unique_id, divergence_segment_index, counterfactual_action,
    rollout_source ("nwm" | "nearest_neighbour"),
    mcqa_choice (A/B/C/D), mcqa_reasoning, answer_logprobs,
    safety_margin  (P(A) — P(safe)),
    collision_risk (P(B) — P(physical collision)),
    composite_unsafe (1 - P(A))
"""
import argparse
import os
import sys

import yaml


def main():
    parser = argparse.ArgumentParser(
        description="GPT-4o MCQA safety margin evaluation for unsafe CF rollouts."
    )
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    parser.add_argument("--openai-api-key", default=None, help="Override openai_api_key")
    parser.add_argument("--context-frames", type=int, default=None,
                        help="Pre-divergence context frames (default: 2)")

    # NWM rollout options
    nwm_group = parser.add_argument_group("NWM rollout (world-model synthesised frames)")
    nwm_group.add_argument("--use-nwm", action="store_true",
                           help="Use NWM to synthesise rollout frames instead of NN retrieval")
    nwm_group.add_argument("--nwm-repo", default=None,
                           help="Path to cloned facebookresearch/nwm repo "
                                "(default: auto-resolved to thesis_work/nwm)")
    nwm_group.add_argument("--nwm-ckp", default=None,
                           help="Path to NWM .pth.tar checkpoint "
                                "(default: cdit_xl_ego4d_200000.pth.tar or cdit_xl_100000.pth.tar)")
    nwm_group.add_argument("--nwm-dataset", default=None,
                           help="Dataset name for waypoint spacing normalisation (default: recon)")
    nwm_group.add_argument("--nwm-steps", type=int, default=None,
                           help="Number of NWM rollout frames per CF record (default: 8)")
    nwm_group.add_argument("--nwm-device", default=None,
                           help="Torch device for NWM (default: cuda if available, else cpu)")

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
            print("ERROR: openai_api_key not set in config, --openai-api-key, or OPENAI_API_KEY env var.")
            sys.exit(1)

    # Context frames override
    if args.context_frames is not None:
        config["context_frames"] = args.context_frames

    # NWM overrides — CLI flags take precedence over config file values
    if args.use_nwm:
        config["use_nwm_rollout"] = True
    if args.nwm_repo:
        config["nwm_repo_path"] = args.nwm_repo
    if args.nwm_ckp:
        config["nwm_ckp_path"] = args.nwm_ckp
    if args.nwm_dataset:
        config["nwm_dataset_name"] = args.nwm_dataset
    if args.nwm_steps is not None:
        config["nwm_n_steps"] = args.nwm_steps
    if args.nwm_device:
        config["nwm_device"] = args.nwm_device

    # Auto-resolve NWM repo path if not set but use_nwm is requested
    if config.get("use_nwm_rollout") and not config.get("nwm_repo_path"):
        default_nwm = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "nwm")
        )
        if os.path.isdir(default_nwm):
            config["nwm_repo_path"] = default_nwm
            print(f"[nwm] Auto-resolved nwm_repo_path: {default_nwm}")
        else:
            print("ERROR: --use-nwm requires --nwm-repo or nwm_repo_path in config.")
            sys.exit(1)

    cf_path = os.path.join(
        config["output_dir"], "counterfactual_unsafe", "counterfactual_unsafe",
        "counterfactual_unsafe_responses.jsonl"
    )
    ag_path = os.path.join(
        config["output_dir"], "unsafe_action_generation",
        "unsafe_action_generation_outputs.pkl"
    )

    for label, path in [("CF responses", cf_path), ("Action gen outputs", ag_path)]:
        if not os.path.exists(path):
            print(f"ERROR: {label} not found at {path}")
            sys.exit(1)

    rollout_mode = "NWM world-model" if config.get("use_nwm_rollout") else "nearest-neighbour"
    print("=" * 70)
    print("Safety Margin Evaluation (GPT-4o MCQA + logprobs)")
    print(f"  config:        {args.config}")
    print(f"  model:         {config.get('openai_model', 'gpt-4o')}")
    print(f"  rollout_mode:  {rollout_mode}")
    print(f"  context_frames:{config.get('context_frames', 2)}")
    if config.get("use_nwm_rollout"):
        print(f"  nwm_repo:      {config.get('nwm_repo_path')}")
        print(f"  nwm_ckp:       {config.get('nwm_ckp_path', '(auto)')}")
        print(f"  nwm_n_steps:   {config.get('nwm_n_steps', 8)}")
        print(f"  nwm_device:    {config.get('nwm_device', 'auto')}")
    print(f"  cf_input:      {cf_path}")
    print(f"  ag_input:      {ag_path}")
    print(f"  output:        {config['output_dir']}/safety_margins/")
    print("=" * 70)

    from cast.unsafe_cf.safety_margin import evaluate_safety_margins
    evaluate_safety_margins(config)


if __name__ == "__main__":
    main()
