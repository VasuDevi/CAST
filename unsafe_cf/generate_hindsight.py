"""GPT-4o hindsight labelling step for the CAST pipeline.

Runs the two-step hindsight pipeline using the OpenAI Responses API instead
of Vertex AI / Gemini Batch:

  Step 1 — hindsight_describe:
      For every consecutive image pair (subsampled by image_sampling_rate)
      in each trajectory, GPT-4o produces a one-sentence scene description.

  Step 2 — hindsight_summarize:
      Groups per-frame descriptions into chunks and generates a list of
      natural-language navigation instructions for each chunk.

Both outputs are written in the same format as the original Vertex pipeline so
the downstream filter step works unchanged.

Output:
    {output_dir}/hindsight/hindsight_describe/hindsight_describe_responses.jsonl
    {output_dir}/hindsight/hindsight_summarize/hindsight_summarize_responses.jsonl

Usage (run from CAST/ directory):
    python unsafe_cf/generate_hindsight.py --config configs/data_gen.yaml

    # Describe step only:
    python unsafe_cf/generate_hindsight.py --config configs/data_gen.yaml --describe-only

    # Summarize step only (describe output must already exist):
    python unsafe_cf/generate_hindsight.py --config configs/data_gen.yaml --summarize-only

    # Process a subset of datasets:
    python unsafe_cf/generate_hindsight.py --config configs/data_gen.yaml \\
        --datasets recon sacson

    # Override parallelism and rate:
    python unsafe_cf/generate_hindsight.py --config configs/data_gen.yaml \\
        --max-workers 8 --request-delay 0.2

Recommended data_gen.yaml additions:
    dataset_path:        /home/vasu/thesis_work/reconstructed_trajectories
    output_dir:          /home/vasu/thesis_work/cast_outputs
    openai_api_key:      sk-...
    openai_model:        gpt-4o
    image_sampling_rate: 3
    min_traj_len:        10
    max_traj_len:        30
    request_delay:       0.5
    save_interval:       50
    max_workers:         4
"""
import argparse
import os
import sys

import yaml


def main():
    parser = argparse.ArgumentParser(
        description="GPT-4o hindsight labelling for CAST trajectories."
    )
    parser.add_argument("--config", required=True, help="Path to data_gen.yaml")
    parser.add_argument("--openai-api-key", default=None, help="Override openai_api_key")
    parser.add_argument("--describe-only", action="store_true",
                        help="Run only the describe step")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Run only the summarize step (requires describe output)")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Only process these dataset subdirectories "
                             "(e.g. --datasets recon sacson)")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="Parallel describe calls (default: 4)")
    parser.add_argument("--request-delay", type=float, default=None,
                        help="Seconds between API calls (default: 0.5)")
    parser.add_argument("--sampling-rate", type=int, default=None,
                        help="Image subsampling rate (default: 3)")
    parser.add_argument("--batch", action="store_true",
                        help="Use OpenAI Batch API (submit all at once, much faster & 50%% cheaper)")
    parser.add_argument("--poll-interval", type=int, default=60,
                        help="Seconds between batch status polls (default: 60)")
    parser.add_argument("--model", default=None,
                        help="Override openai_model in config (e.g. gpt-4o-mini)")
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

    # CLI overrides
    if args.datasets:
        config["datasets"] = args.datasets
    if args.max_workers is not None:
        config["max_workers"] = args.max_workers
    if args.request_delay is not None:
        config["request_delay"] = args.request_delay
    if args.sampling_rate is not None:
        config["image_sampling_rate"] = args.sampling_rate
    if args.model is not None:
        config["openai_model"] = args.model

    # Resolve default prompt/schema paths relative to CAST root
    cast_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for key, rel in [
        ("hindsight_describe_prompt",  "cast/data/prompts/hindsight_describe_prompt.txt"),
        ("hindsight_summarize_prompt", "cast/data/prompts/hindsight_summarize_prompt.txt"),
        ("hindsight_describe_schema",  "cast/data/schemas/hindsight_describe_schema.json"),
        ("hindsight_summarize_schema", "cast/data/schemas/hindsight_summarize_schema.json"),
    ]:
        if not config.get(key) or config[key].startswith("/path/to"):
            config[key] = os.path.join(cast_root, rel)

    if not os.path.isdir(config.get("dataset_path", "")):
        print(f"ERROR: dataset_path not found: {config.get('dataset_path')}")
        print("       Set dataset_path: /home/vasu/thesis_work/reconstructed_trajectories")
        sys.exit(1)

    from cast.unsafe_cf.hindsight_openai import (
        hindsight_describe_openai,
        hindsight_summarize_openai,
        hindsight_describe_batch,
        hindsight_summarize_batch,
    )

    describe_out = os.path.join(
        config["output_dir"], "hindsight", "hindsight_describe",
        "hindsight_describe_responses.jsonl"
    )
    summarize_out = os.path.join(
        config["output_dir"], "hindsight", "hindsight_summarize",
        "hindsight_summarize_responses.jsonl"
    )

    mode = "batch" if args.batch else "realtime"
    print("=" * 70)
    print("CAST Hindsight Labelling (GPT-4o)")
    print(f"  config:         {args.config}")
    print(f"  dataset_path:   {config['dataset_path']}")
    print(f"  datasets:       {config.get('datasets', 'all')}")
    print(f"  model:          {config.get('openai_model', 'gpt-4o')}")
    print(f"  mode:           {mode}")
    print(f"  sampling_rate:  {config.get('image_sampling_rate', 3)}")
    if not args.batch:
        print(f"  max_workers:    {config.get('max_workers', 4)}")
        print(f"  request_delay:  {config.get('request_delay', 0.5)}s")
    else:
        print(f"  poll_interval:  {args.poll_interval}s")
    print(f"  describe  →     {describe_out}")
    print(f"  summarize →     {summarize_out}")
    print("=" * 70)

    if args.batch:
        if args.summarize_only:
            print("\n[skipping describe step — --summarize-only]")
            hindsight_summarize_batch(config, poll_interval=args.poll_interval)
        elif args.describe_only:
            hindsight_describe_batch(config, poll_interval=args.poll_interval)
        else:
            hindsight_describe_batch(config, poll_interval=args.poll_interval)
            print()
            hindsight_summarize_batch(config, poll_interval=args.poll_interval)
    elif args.summarize_only:
        print("\n[skipping describe step — --summarize-only]")
        hindsight_summarize_openai(config)
    elif args.describe_only:
        hindsight_describe_openai(config)
    else:
        hindsight_describe_openai(config)
        print()
        hindsight_summarize_openai(config)

    print("\n" + "=" * 70)
    print("Hindsight labelling complete.")
    print(f"  describe:  {describe_out}")
    print(f"  summarize: {summarize_out}")
    print("\nNext step:")
    print(f"  python cast/data/generate_cast_dataset.py --filter-step --config {args.config}")
    print("=" * 70)


if __name__ == "__main__":
    main()
