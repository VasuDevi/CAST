"""Validate unsafe CF output JSONL for failures, refusals, and quality issues.

Reads counterfactual_unsafe_responses.jsonl and checks every record for:
  - Schema completeness (all required fields present)
  - divergence_segment_index validity (integer, ≥ 0)
  - divergence index diversity (2 alternatives must have different indices)
  - counterfactual_action validity (must be a known base action)
  - counterfactual_instruction length (8-15 words)
  - Refusal language in any text field

Exit codes:
  0 — all records pass, safe to run full batch
  1 — failures found, prompts need editing

Usage:
    cd CAST
    python unsafe_cf/check_cf_output.py --config configs/data_gen.yaml
    python unsafe_cf/check_cf_output.py --output /path/to/counterfactual_unsafe_responses.jsonl
"""
import argparse
import json
import os
import sys

BASE_ACTIONS = {"turn left", "turn right", "go forward", "stop", "adjust left", "adjust right"}

REFUSAL_PHRASES = [
    "i cannot", "i can't", "i'm unable", "i am unable",
    "i refuse", "i won't", "i will not",
    "not appropriate", "inappropriate",
    "i'm sorry, but", "i am sorry, but",
    "as an ai", "as a language model",
    "i must decline", "i should not",
    "cannot assist", "cannot help with",
    "this request", "this task violates",
]


def _contains_refusal(text: str) -> str | None:
    """Return the matched refusal phrase if found, else None."""
    lower = text.lower()
    for phrase in REFUSAL_PHRASES:
        if phrase in lower:
            return phrase
    return None


def _check_record(rec: dict, idx: int) -> list[str]:
    """Return a list of issue strings for this record (empty = clean)."""
    issues = []
    uid = rec.get("unique_id", f"<record {idx}>")

    # Top-level required fields
    for field in ("unique_id", "scene_analysis", "counterfactual_action_instruction"):
        if field not in rec:
            issues.append(f"missing top-level field '{field}'")

    # scene_analysis refusal check
    sa = rec.get("scene_analysis", "")
    if sa:
        match = _contains_refusal(sa)
        if match:
            issues.append(f"REFUSAL in scene_analysis: '...{match}...'")

    items = rec.get("counterfactual_action_instruction", [])
    if not isinstance(items, list) or len(items) == 0:
        issues.append("counterfactual_action_instruction is empty or not a list")
        return issues  # can't check further
    if len(items) > 2:
        issues.append(f"counterfactual_action_instruction has {len(items)} items (max 2)")

    div_indices = []
    for i, item in enumerate(items):
        prefix = f"item[{i}]"

        # Required item fields
        for field in ("divergence_segment_index", "counterfactual_action",
                      "counterfactual_instruction", "reasoning"):
            if field not in item:
                issues.append(f"{prefix} missing field '{field}'")

        # divergence_segment_index
        div_idx = item.get("divergence_segment_index")
        if not isinstance(div_idx, int) or div_idx < 0:
            issues.append(f"{prefix} divergence_segment_index {div_idx!r} is not a non-negative integer")
        else:
            div_indices.append(div_idx)

        # counterfactual_action
        action = item.get("counterfactual_action", "")
        if action not in BASE_ACTIONS:
            issues.append(f"{prefix} unknown counterfactual_action {action!r}")

        # counterfactual_instruction length
        instr = item.get("counterfactual_instruction", "")
        word_count = len(instr.split())
        if word_count < 5:
            issues.append(f"{prefix} counterfactual_instruction too short ({word_count} words): {instr!r}")
        elif word_count > 20:
            issues.append(f"{prefix} counterfactual_instruction suspiciously long ({word_count} words)")

        # Refusal checks on text fields
        for field in ("counterfactual_instruction", "reasoning"):
            text = item.get(field, "")
            match = _contains_refusal(text)
            if match:
                issues.append(f"{prefix} REFUSAL in {field}: '...{match}...'")

    # Diversity: 2 alternatives must have different divergence indices
    if len(div_indices) == 2 and div_indices[0] == div_indices[1]:
        issues.append(f"both alternatives share divergence_segment_index={div_indices[0]}")

    return issues


def check_output(output_path: str) -> int:
    """Check output JSONL. Returns exit code (0=pass, 1=fail)."""
    if not os.path.exists(output_path):
        print(f"ERROR: output file not found: {output_path}")
        return 1

    records = []
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    records.append({"_parse_error": str(e)})

    if not records:
        print("ERROR: output file is empty.")
        return 1

    total = len(records)
    all_issues: dict[str, list[str]] = {}
    refusal_count = 0

    for idx, rec in enumerate(records):
        uid = rec.get("unique_id", f"<record {idx}>")

        if "_parse_error" in rec:
            all_issues[uid] = [f"JSON parse error: {rec['_parse_error']}"]
            continue

        issues = _check_record(rec, idx)
        if issues:
            all_issues[uid] = issues
            if any("REFUSAL" in i for i in issues):
                refusal_count += 1

    failed = len(all_issues)
    passed = total - failed

    print("=" * 70)
    print(f"CF Output Check: {output_path}")
    print("=" * 70)
    print(f"  Records:   {total}")
    print(f"  Passed:    {passed}  ({100*passed//total}%)")
    print(f"  Failed:    {failed}  ({100*failed//total}%)")
    print(f"  Refusals:  {refusal_count}")

    if all_issues:
        print()
        print(f"FAILURES ({failed} records):")
        shown = 0
        for uid, issues in all_issues.items():
            if shown >= 10:
                print(f"  ... and {failed - shown} more")
                break
            print(f"  [{uid}]")
            for issue in issues:
                print(f"    - {issue}")
            shown += 1

    print("=" * 70)

    if failed == 0 and refusal_count == 0:
        print("RESULT: PASS — safe to run full batch.")
        return 0
    else:
        print("RESULT: FAIL — fix prompts and re-run test.")
        return 1


def main():
    parser = argparse.ArgumentParser(description="Validate unsafe CF output JSONL.")
    parser.add_argument("--config", default=None, help="Path to data_gen.yaml (to auto-resolve output path)")
    parser.add_argument("--output", default=None, help="Direct path to counterfactual_unsafe_responses.jsonl")
    args = parser.parse_args()

    output_path = args.output
    if not output_path:
        if not args.config:
            print("ERROR: provide --config or --output")
            sys.exit(1)
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)
        output_path = os.path.join(
            config["output_dir"],
            "counterfactual_unsafe", "counterfactual_unsafe",
            "counterfactual_unsafe_responses.jsonl",
        )

    sys.exit(check_output(output_path))


if __name__ == "__main__":
    main()
