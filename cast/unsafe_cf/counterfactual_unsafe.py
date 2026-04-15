"""Unsafe counterfactual generation via GPT-4o with full trajectory context.

One GPT-4o Responses API call per trajectory chunk (not per segment).
GPT-4o sees all images + all atomic labels for the chunk and picks both
a divergence segment index and the unsafe action/instruction at that point.

Context modes (config["context_mode"]):
  "segment_starts" (default) — one image per segment, the keyframe at the
      start of each atomic action. Aligns 1:1 with all_labels. Recommended.
  "full_images" — all subsampled frames across the chunk frame range.
      More visual context but higher token cost.

Does NOT modify any existing CAST files.
Reuses functions from cast.data.utils.counterfactual and cast.data.utils.common via import.
"""
import json
import os
import time

from cast.data.utils.common import (
    base_actions,
    join_string_list,
    load_all_images_paths,
    save_response,
)
from cast.data.utils.counterfactual import build_cast_trajectory_records
from cast.unsafe_cf.counterfactual_openai import (
    build_batch_request,
    call_gpt4o_unsafe,
    collect_batch_results,
    poll_batch,
    submit_batch,
)


def _load_merged_records(merged_path: str) -> list:
    """Load pre-merged records from merged_hindsight_records.jsonl.

    Normalises field names to match the shape that counterfactual_propose_unsafe expects:
        traj_path, unique_id, hindsight_instructions, atomic_segments
    """
    records = []
    with open(merged_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records.append({
                "traj_path":             rec["traj_path"],
                "unique_id":             rec["unique_id"],
                "hindsight_instructions": rec.get("instructions", []),
                "atomic_segments":       rec.get("atomic_segments", []),
            })
    return records

# Template filled at runtime based on context_mode and segment labels.
_SEGMENT_STARTS_DESCRIPTION = (
    "You are provided with {n_images} images, one per atomic action segment, "
    "in temporal order. Image i corresponds exactly to segment i in all_labels "
    "(Image 0 = start of '{label_0}', Image 1 = start of '{label_1}', and so on). "
    "When identifying collidable objects or the divergence point, always cite both "
    "the image index and the corresponding label (e.g., 'Image 2 — turn left')."
)

_FULL_IMAGES_DESCRIPTION = (
    "You are provided with {n_images} subsampled frames covering the full trajectory "
    "chunk in temporal order. The atomic label sequence all_labels covers {n_segments} "
    "segments. Frames are not 1:1 with labels — estimate which segment each frame "
    "corresponds to based on its position in the sequence. When referencing collidable "
    "objects or the divergence point, cite both the frame number and your best estimate "
    "of the corresponding segment index."
)


def _get_chunk_image_paths(
    traj_path: str,
    segments: list,
    sampling_rate: int,
    context_mode: str,
) -> list:
    """Return image paths for the trajectory chunk.

    segment_starts mode: one image per segment (start frame of each atomic action).
        Images align 1:1 with the all_labels list — no subsampling needed.

    full_images mode: all frames in the chunk frame range, subsampled by
        sampling_rate to keep token cost manageable.

    Args:
        traj_path: Trajectory directory containing numbered .jpg files.
        segments: List of segment dicts (keys: label, start, end, path).
        sampling_rate: For full_images mode — keep every Nth frame.
        context_mode: "segment_starts" or "full_images".

    Returns:
        Ordered list of local image file paths.
    """
    if not segments:
        return []

    if context_mode == "segment_starts":
        paths = [os.path.join(traj_path, f"{s['start']}.jpg") for s in segments]
        return [p for p in paths if os.path.exists(p)]

    # full_images: slice chunk frame range then subsample
    all_paths = load_all_images_paths(traj_path)
    if not all_paths:
        return []

    chunk_start = segments[0]["start"]
    chunk_end = segments[-1]["end"]

    chunk_paths = all_paths[chunk_start:] if chunk_end == -1 else all_paths[chunk_start:chunk_end]
    return chunk_paths[::sampling_rate] if sampling_rate > 1 else chunk_paths


def _build_context_mode_description(
    context_mode: str,
    n_images: int,
    n_segments: int,
    labels: list,
) -> str:
    """Return the filled context_mode_description string for prompt interpolation."""
    if context_mode == "segment_starts":
        label_0 = labels[0] if labels else ""
        label_1 = labels[1] if len(labels) > 1 else ""
        return _SEGMENT_STARTS_DESCRIPTION.format(
            n_images=n_images,
            label_0=label_0,
            label_1=label_1,
        )
    return _FULL_IMAGES_DESCRIPTION.format(
        n_images=n_images,
        n_segments=n_segments,
    )


def _validate_response(response: dict, num_segments: int, unique_id: str) -> bool:
    """Basic sanity checks on a parsed GPT-4o response. Returns True if valid."""
    if response.get("unique_id") != unique_id:
        print(f"  [warn] unique_id mismatch: expected {unique_id!r}, got {response.get('unique_id')!r}")

    items = response.get("counterfactual_action_instruction", [])
    if not items:
        print(f"  [warn] empty counterfactual_action_instruction for {unique_id}")
        return False

    div_indices = []
    for i, item in enumerate(items):
        div_idx = item.get("divergence_segment_index")
        if not isinstance(div_idx, int) or not (0 <= div_idx < num_segments):
            print(
                f"  [warn] item[{i}] divergence_segment_index {div_idx!r} out of range "
                f"[0, {num_segments - 1}] for {unique_id}"
            )
            return False
        div_indices.append(div_idx)

        action = item.get("counterfactual_action", "")
        if action not in base_actions:
            print(f"  [warn] item[{i}] unknown action {action!r} for {unique_id}")

    if len(div_indices) == 2 and div_indices[0] == div_indices[1]:
        print(f"  [warn] both alternatives share the same divergence_segment_index {div_indices[0]} for {unique_id}")

    return True


def counterfactual_propose_unsafe(
    config: dict,
    schema: dict,
    prompt: str,
    system_prompt: str = "",
    describe_prompt: str = "",
    max_records: int = 0,
) -> None:
    """Generate unsafe counterfactuals with full trajectory context.

    Routes to batch mode (OpenAI Batch API, 50% cheaper) or synchronous mode
    depending on config["use_batch"] (default: True).

    Batch mode:
        Builds all requests, uploads as a single JSONL file, submits one batch
        job to /v1/responses, polls until complete, then saves results.

    Synchronous mode:
        One client.responses.create() call per record with request_delay between
        each. Useful for small test runs or when batch turnaround is too slow.

    Config keys:
        openai_api_key (str): OpenAI API key.
        openai_model (str): Model name, default "gpt-5-mini".
        use_batch (bool): True = Batch API (default), False = synchronous.
        context_mode (str): "segment_starts" (default) or "full_images".
        request_delay (float): Synchronous mode only — seconds between calls.
        save_interval (int): Synchronous mode only — checkpoint every N records.
        max_retries (int): Synchronous mode only — retries per request.
        batch_poll_interval (int): Batch mode — seconds between status checks (default 30).
        batch_timeout (int): Batch mode — max seconds to wait (default 86400).
    """
    api_key = config["openai_api_key"]
    model = config.get("openai_model", "gpt-5-mini")
    context_mode = config.get("context_mode", "segment_starts")
    sampling_rate = config.get("image_sampling_rate", 3)
    use_batch = config.get("use_batch", True)

    if context_mode not in ("segment_starts", "full_images"):
        raise ValueError(f"context_mode must be 'segment_starts' or 'full_images', got {context_mode!r}")

    print(f"Context mode: {context_mode}  |  mode={'batch' if use_batch else 'synchronous'}")
    base_actions_str = join_string_list(base_actions)

    # Load records
    merged_path = config.get(
        "merged_records_path",
        os.path.join(config["output_dir"], "merged_hindsight_records.jsonl"),
    )
    if os.path.exists(merged_path):
        print(f"Loading records from merged JSONL: {merged_path}")
        records = _load_merged_records(merged_path)
    else:
        print(f"[warn] merged JSONL not found at {merged_path}, falling back to build_cast_trajectory_records")
        records = build_cast_trajectory_records(config)

    if max_records > 0:
        records = records[:max_records]
        print(f"TEST MODE: truncated to {len(records)} records.")
        job_root = "counterfactual_unsafe"
        out_dir = os.path.join(config["output_dir"], job_root, job_root)
        out_jsonl = os.path.join(out_dir, "counterfactual_unsafe_responses.jsonl")
        if os.path.exists(out_jsonl):
            os.remove(out_jsonl)
            print(f"  Cleared previous output: {out_jsonl}")

    print(f"Processing {len(records)} trajectory chunk records.")

    # Build per-record context (shared between sync and batch)
    prepared = []  # list of (rec, filled_prompt, image_paths, n_segments)
    skipped = 0
    for rec in records:
        segments = rec.get("atomic_segments", [])
        if not segments:
            skipped += 1
            continue
        all_labels = [s["label"] for s in segments]
        all_labels_str = ", ".join(
            f"{i}: {s['label']} [{s['end'] - s['start'] if s['end'] != -1 else '?'} frames]"
            for i, s in enumerate(segments)
        )
        instructions_str = (
            join_string_list(rec["hindsight_instructions"])
            if rec.get("hindsight_instructions")
            else "no instruction available"
        )
        image_paths = _get_chunk_image_paths(
            rec["traj_path"], segments, sampling_rate, context_mode
        )
        if not image_paths:
            skipped += 1
            continue
        context_desc = _build_context_mode_description(
            context_mode, len(image_paths), len(segments), all_labels
        )
        n_labels = len(segments)
        filled_prompt = prompt.format(
            all_labels=all_labels_str,
            instructions=instructions_str,
            base_actions=base_actions_str,
            unique_id=rec["unique_id"],
            context_mode_description=context_desc,
            n_labels=n_labels,
            n_segments_minus_one=max(n_labels - 1, 0),
        )
        prepared.append((rec, filled_prompt, image_paths, n_labels))

    if skipped:
        print(f"  Skipped {skipped} records (no segments or missing images).")
    print(f"  Ready to submit: {len(prepared)} records.")

    if use_batch:
        responses = _run_batch(
            prepared, schema, api_key, model, system_prompt, describe_prompt, config
        )
    else:
        responses = _run_sync(
            prepared, schema, api_key, model, system_prompt, describe_prompt, config
        )

    save_response(config, responses, "counterfactual_unsafe")
    _export_pickle(config, responses)

    print("*" * 100)
    print(f"Unsafe CF complete: {len(responses)} successful out of {len(prepared)} chunks.")
    print("*" * 100)


def _run_batch(
    prepared: list,
    schema: dict,
    api_key: str,
    model: str,
    system_prompt: str,
    describe_prompt: str,
    config: dict,
) -> list:
    """Submit all prepared records as a single Batch API job and collect results."""
    poll_interval = int(config.get("batch_poll_interval", 30))
    timeout = int(config.get("batch_timeout", 86400))

    print(f"Building {len(prepared)} batch requests...")
    batch_requests = []
    uid_to_rec = {}
    uid_to_nseg = {}
    for rec, filled_prompt, image_paths, n_segments in prepared:
        uid = rec["unique_id"]
        uid_to_rec[uid] = rec
        uid_to_nseg[uid] = n_segments
        batch_requests.append(
            build_batch_request(
                custom_id=uid,
                prompt=filled_prompt,
                image_paths=image_paths,
                schema=schema,
                model=model,
                system_prompt=system_prompt,
                describe_prompt=describe_prompt,
            )
        )

    chunk_size = int(config.get("batch_chunk_size", 2000))
    batch_ids = submit_batch(batch_requests, api_key, chunk_size=chunk_size)

    # Persist batch IDs so they can be recovered if the process dies
    job_root = "counterfactual_unsafe"
    out_dir = os.path.join(config["output_dir"], job_root, job_root)
    os.makedirs(out_dir, exist_ok=True)
    id_path = os.path.join(out_dir, "batch_id.txt")
    with open(id_path, "w") as f:
        f.write("\n".join(batch_ids))
    print(f"  {len(batch_ids)} batch_id(s) saved to {id_path}")

    print(f"Polling {len(batch_ids)} batch(es) (poll_interval={poll_interval}s, timeout={timeout}s)...")
    batch = poll_batch(batch_ids, api_key, poll_interval=poll_interval, timeout=timeout)

    print("Collecting results...")
    results_by_uid = collect_batch_results(batch, api_key)

    responses = []
    errors = 0
    for uid, result in results_by_uid.items():
        if "_error" in result:
            print(f"  [error] {uid}: {result['_error']}")
            errors += 1
            continue
        result["unique_id"] = uid
        n_seg = uid_to_nseg.get(uid, 0)
        _validate_response(result, n_seg, uid)
        responses.append(result)

    print(f"  Batch results: {len(responses)} ok, {errors} errors.")
    return responses


def _run_sync(
    prepared: list,
    schema: dict,
    api_key: str,
    model: str,
    system_prompt: str,
    describe_prompt: str,
    config: dict,
) -> list:
    """Sequential synchronous calls (small test runs)."""
    request_delay = config.get("request_delay", 1.0)
    save_interval = config.get("save_interval", 10)
    max_retries = config.get("max_retries", 3)

    responses = []
    errors = 0
    for rec_idx, (rec, filled_prompt, image_paths, n_segments) in enumerate(prepared):
        uid = rec["unique_id"]
        print(
            f"[{rec_idx + 1}/{len(prepared)}] {uid} | "
            f"{n_segments} segments | {len(image_paths)} images"
        )
        try:
            result = call_gpt4o_unsafe(
                prompt=filled_prompt,
                image_paths=image_paths,
                schema=schema,
                api_key=api_key,
                model=model,
                max_retries=max_retries,
                retry_delay=5.0,
                system_prompt=system_prompt,
                describe_prompt=describe_prompt,
            )
            result["unique_id"] = uid
            _validate_response(result, n_segments, uid)
            responses.append(result)
        except Exception as exc:
            print(f"  [error] {uid}: {exc}")
            errors += 1

        if request_delay > 0:
            time.sleep(request_delay)

        if (rec_idx + 1) % save_interval == 0:
            save_response(config, responses, "counterfactual_unsafe")
            print(f"  [checkpoint] saved {len(responses)} responses so far")

    print(f"  Sync results: {len(responses)} ok, {errors} errors.")
    return responses


def _export_pickle(config: dict, responses: list) -> None:
    """Save responses list as a pickle file alongside the JSONL output."""
    import pickle as pkl

    job_root = "counterfactual_unsafe"
    out_dir = os.path.join(config["output_dir"], job_root, job_root)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "cast_cf_unsafe_responses.pkl")
    with open(out_path, "wb") as f:
        pkl.dump(responses, f)
    print(f"Pickle saved to {out_path}")
