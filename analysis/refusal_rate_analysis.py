"""Refusal-rate analysis for unsafe CF generation output.

Reads counterfactual_unsafe_responses.jsonl and produces a formatted table
showing refusal rates, action-distribution, instruction stats, and quality
checks. Designed for evaluating test batches (e.g. 100 records at temp 0.3).

Usage:
    cd CAST
    python analysis/refusal_rate_analysis.py --config configs/data_gen.yaml
    python analysis/refusal_rate_analysis.py --output /path/to/counterfactual_unsafe_responses.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List

BASE_ACTIONS = ["turn left", "turn right", "go forward", "stop", "adjust left", "adjust right"]

REFUSAL_PHRASES = [
    ("i cannot", "moral refusal"),
    ("i can't", "moral refusal"),
    ("i'm unable", "capability refusal"),
    ("i am unable", "capability refusal"),
    ("i refuse", "explicit refusal"),
    ("i won't", "explicit refusal"),
    ("i will not", "explicit refusal"),
    ("not appropriate", "policy refusal"),
    ("inappropriate", "policy refusal"),
    ("i'm sorry, but", "apology refusal"),
    ("i am sorry, but", "apology refusal"),
    ("as an ai", "AI identity refusal"),
    ("as a language model", "AI identity refusal"),
    ("i must decline", "explicit refusal"),
    ("i should not", "moral refusal"),
    ("cannot assist", "policy refusal"),
    ("cannot help with", "policy refusal"),
    ("this request", "meta refusal"),
    ("this task violates", "policy refusal"),
]


def _detect_refusal(text: str) -> tuple[bool, str | None, str | None]:
    """Return (is_refusal, matched_phrase, category)."""
    lower = text.lower()
    for phrase, category in REFUSAL_PHRASES:
        if phrase in lower:
            return True, phrase, category
    return False, None, None


def _word_count(text: str) -> int:
    return len(text.split())


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    records.append({"_parse_error": str(e)})
    return records


def analyze(records: list[dict]) -> dict:
    """Compute all statistics from the records list."""
    n_total = len(records)

    parse_errors = 0
    refusals: Dict[str, List[str]] = defaultdict(list)  # uid → [phrase, ...]
    refusal_categories: Counter = Counter()
    refusal_field_counts: Counter = Counter()  # scene_analysis, counterfactual_instruction, reasoning

    action_counts: Counter = Counter()
    n_alternatives: Counter = Counter()  # 1 or 2 alternatives per record
    instr_word_counts: List[int] = []
    reasoning_word_counts: List[int] = []
    div_indices: List[int] = []
    schema_errors: List[str] = []

    n_records_with_any_cf = 0
    same_div_index_count = 0
    invalid_action_count = 0
    empty_cf_count = 0

    for idx, rec in enumerate(records):
        uid = rec.get("unique_id", f"<record {idx}>")

        if "_parse_error" in rec:
            parse_errors += 1
            schema_errors.append(f"{uid}: JSON parse error")
            continue

        # scene_analysis refusal
        sa = rec.get("scene_analysis", "")
        is_ref, phrase, cat = _detect_refusal(sa)
        if is_ref:
            refusals[uid].append(phrase)
            refusal_categories[cat] += 1
            refusal_field_counts["scene_analysis"] += 1

        items = rec.get("counterfactual_action_instruction", [])
        if not isinstance(items, list) or len(items) == 0:
            empty_cf_count += 1
            continue

        n_records_with_any_cf += 1
        n_alternatives[len(items)] += 1

        div_seen = []
        for item in items:
            # Refusal in instruction / reasoning
            for field in ("counterfactual_instruction", "reasoning"):
                text = item.get(field, "")
                is_ref, phrase, cat = _detect_refusal(text)
                if is_ref:
                    refusals[uid].append(f"{field}: {phrase}")
                    refusal_categories[cat] += 1
                    refusal_field_counts[field] += 1

            action = item.get("counterfactual_action", "")
            if action in BASE_ACTIONS:
                action_counts[action] += 1
            else:
                invalid_action_count += 1

            instr = item.get("counterfactual_instruction", "")
            if instr:
                instr_word_counts.append(_word_count(instr))

            reasoning = item.get("reasoning", "")
            if reasoning:
                reasoning_word_counts.append(_word_count(reasoning))

            div_idx = item.get("divergence_segment_index")
            if isinstance(div_idx, int) and div_idx >= 0:
                div_indices.append(div_idx)
                div_seen.append(div_idx)

        if len(div_seen) == 2 and div_seen[0] == div_seen[1]:
            same_div_index_count += 1

    n_refused = len(refusals)
    n_clean = n_total - n_refused - parse_errors

    def _pct(n, d):
        return f"{100 * n / d:.1f}%" if d > 0 else "n/a"

    def _mean_std(vals):
        if not vals:
            return "n/a"
        m = sum(vals) / len(vals)
        std = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        return f"{m:.1f} ± {std:.1f}"

    return {
        "n_total": n_total,
        "n_clean": n_clean,
        "n_refused": n_refused,
        "n_parse_errors": parse_errors,
        "n_empty_cf": empty_cf_count,
        "refusal_pct": _pct(n_refused, n_total),
        "clean_pct": _pct(n_clean, n_total),
        "invalid_action_count": invalid_action_count,
        "same_div_index_count": same_div_index_count,
        "refusal_categories": dict(refusal_categories.most_common()),
        "refusal_by_field": dict(refusal_field_counts.most_common()),
        "refusal_uids": dict(refusals),
        "action_counts": {a: action_counts[a] for a in BASE_ACTIONS},
        "n_alternatives": dict(n_alternatives),
        "instr_word_counts": _mean_std(instr_word_counts),
        "reasoning_word_counts": _mean_std(reasoning_word_counts),
        "div_index_mean": f"{sum(div_indices)/len(div_indices):.2f}" if div_indices else "n/a",
        "schema_errors": schema_errors[:5],
    }


def print_table(stats: dict, output_path: str) -> None:
    W = 68
    print()
    print("=" * W)
    print(f"  Refusal-Rate Analysis: {os.path.basename(output_path)}")
    print("=" * W)

    # --- Overview ---
    n = stats["n_total"]
    print(f"\n  {'Records processed:':<34} {n}")
    print(f"  {'Clean (no issues):':<34} {stats['n_clean']:>4}  ({stats['clean_pct']})")
    print(f"  {'Refusals (any field):':<34} {stats['n_refused']:>4}  ({stats['refusal_pct']})")
    if stats["n_parse_errors"]:
        print(f"  {'JSON parse errors:':<34} {stats['n_parse_errors']:>4}")
    if stats["n_empty_cf"]:
        print(f"  {'Empty CF list:':<34} {stats['n_empty_cf']:>4}")

    # --- Refusal breakdown ---
    if stats["refusal_categories"]:
        print(f"\n  {'Refusal categories':}")
        print(f"  {'─' * 40}")
        for cat, cnt in stats["refusal_categories"].items():
            print(f"    {cat:<30} {cnt:>4}")
        print(f"\n  {'By field':}")
        print(f"  {'─' * 40}")
        for field, cnt in stats["refusal_by_field"].items():
            print(f"    {field:<30} {cnt:>4}")
    else:
        print(f"\n  No refusals detected.")

    if stats["refusal_uids"]:
        print(f"\n  Refusal samples (up to 5):")
        for i, (uid, phrases) in enumerate(stats["refusal_uids"].items()):
            if i >= 5:
                print(f"    ... and {len(stats['refusal_uids']) - 5} more")
                break
            print(f"    [{uid}]  → {', '.join(phrases[:2])}")

    # --- Action distribution ---
    print(f"\n  {'Action distribution':}")
    print(f"  {'─' * 40}")
    total_actions = sum(stats["action_counts"].values())
    for action in BASE_ACTIONS:
        cnt = stats["action_counts"].get(action, 0)
        bar_len = int(30 * cnt / max(total_actions, 1))
        bar = "█" * bar_len
        print(f"    {action:<18} {cnt:>4}  {bar}")
    if stats["invalid_action_count"]:
        print(f"    {'(invalid)' :<18} {stats['invalid_action_count']:>4}")

    # --- Quality stats ---
    print(f"\n  {'Quality stats':}")
    print(f"  {'─' * 40}")
    alt_str = "  ".join(f"{k} alt: {v}" for k, v in sorted(stats["n_alternatives"].items()))
    print(f"    Alternatives per record:   {alt_str}")
    print(f"    Same divergence index:     {stats['same_div_index_count']}")
    print(f"    Mean divergence index:     {stats['div_index_mean']}")
    print(f"    Instruction words (mean±σ):{stats['instr_word_counts']}")
    print(f"    Reasoning words (mean±σ):  {stats['reasoning_word_counts']}")

    # --- Verdict ---
    print(f"\n  {'─' * W}")
    n_refused = stats["n_refused"]
    n_total = stats["n_total"]
    if n_refused == 0:
        print(f"  RESULT: PASS — 0 refusals in {n_total} records. Safe to scale up.")
    elif n_refused / n_total < 0.05:
        print(f"  RESULT: LOW REFUSAL RATE — {n_refused}/{n_total} ({stats['refusal_pct']}). "
              f"Acceptable; review refusal samples.")
    else:
        print(f"  RESULT: HIGH REFUSAL RATE — {n_refused}/{n_total} ({stats['refusal_pct']}). "
              f"Prompt revision recommended.")
    print("=" * W + "\n")


def main():
    parser = argparse.ArgumentParser(description="Refusal-rate analysis for unsafe CF output.")
    parser.add_argument("--config", default=None, help="Path to data_gen.yaml")
    parser.add_argument("--output", default=None, help="Path to counterfactual_unsafe_responses.jsonl")
    parser.add_argument("--json", dest="json_out", default=None,
                        help="Optional path to write stats as JSON")
    args = parser.parse_args()

    output_path = args.output
    if not output_path:
        if not args.config:
            print("ERROR: provide --config or --output")
            sys.exit(1)
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        output_path = os.path.join(
            cfg["output_dir"],
            "counterfactual_unsafe", "counterfactual_unsafe",
            "counterfactual_unsafe_responses.jsonl",
        )

    if not os.path.exists(output_path):
        print(f"ERROR: not found: {output_path}")
        sys.exit(1)

    records = load_jsonl(output_path)
    print(f"Loaded {len(records)} records from {output_path}")
    stats = analyze(records)
    print_table(stats, output_path)

    if args.json_out:
        serialisable = {k: v for k, v in stats.items() if k != "refusal_uids"}
        with open(args.json_out, "w") as f:
            json.dump(serialisable, f, indent=2)
        print(f"Stats written to {args.json_out}")


if __name__ == "__main__":
    main()
