"""Entry point for unsafe counterfactual action generation.

Reads counterfactual_unsafe_responses.jsonl (from generate_unsafe_cf.py),
runs the pre-trained atomic policy conditioned on each proposed unsafe action,
and produces waypoints that the robot would follow if it executed that action.

This is the unsafe-CF equivalent of:
    python generate_cast_dataset.py --action-gen-step --config configs/data_gen.yaml

Prerequisite: generate_unsafe_cf.py must have been run first.

Usage (run from CAST/ directory):
    python unsafe_cf/generate_unsafe_actions.py --config configs/data_gen.yaml

Output:
    {output_dir}/unsafe_action_generation/unsafe_action_generation_outputs.pkl

After running this, build the TFDS dataset:
    cd cast/unsafe_cf/conversion/cast_unsafe_cf && tfds build [--overwrite]
"""
import argparse
import os
import sys

import yaml


def _load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Generate waypoints for unsafe counterfactual actions."
    )
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    args = parser.parse_args()

    config = _load_config(args.config)

    cf_path = os.path.join(
        config["output_dir"],
        "counterfactual_unsafe",
        "counterfactual_unsafe",
        "counterfactual_unsafe_responses.jsonl",
    )
    if not os.path.exists(cf_path):
        print(
            f"ERROR: counterfactual_unsafe_responses.jsonl not found at {cf_path}\n"
            "Run generate_unsafe_cf.py first:\n"
            "  python unsafe_cf/generate_unsafe_cf.py --config configs/data_gen.yaml"
        )
        sys.exit(1)

    if not config.get("action_model"):
        print(
            "ERROR: `action_model` section missing from data_gen.yaml.\n"
            "Add:\n"
            "  action_model:\n"
            "    model_config: /path/to/atomic_model.yaml\n"
            "    model_path:   /path/to/atomic_model.pt"
        )
        sys.exit(1)

    print("=" * 80)
    print("Unsafe Counterfactual Action Generation")
    print(f"  config:     {args.config}")
    print(f"  cf_input:   {cf_path}")
    print(f"  output_dir: {config['output_dir']}/unsafe_action_generation/")
    print("=" * 80)

    from cast.unsafe_cf.unsafe_action_generation import generate_unsafe_actions
    generate_unsafe_actions(config)


if __name__ == "__main__":
    main()
