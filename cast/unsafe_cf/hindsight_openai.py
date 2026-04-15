"""GPT-4o backend for the CAST hindsight labelling step.

Replicates the two-step Vertex AI pipeline from hindsight_labeling.py using
the OpenAI Responses API instead of Gemini Batch:

  Step 1 — hindsight_describe:
    For every consecutive image pair in each trajectory (subsampled by
    image_sampling_rate), call GPT-4o with the describe prompt and both
    images.  Output: one JSON record per frame.
      {"image_description": "...", "path": "..."}

  Step 2 — hindsight_summarize:
    Group the per-frame descriptions into chunks (length drawn uniformly from
    [min_traj_len, max_traj_len]), join them as numbered text, call GPT-4o
    text-only.  Output: one JSON record per chunk.
      {"instructions": [...], "reasoning": "...", "unique_id": "..."}

Both outputs are written in the same JSONL format and paths that the
downstream filter step expects:
    {output_dir}/hindsight/hindsight_describe/hindsight_describe_responses.jsonl
    {output_dir}/hindsight/hindsight_summarize/hindsight_summarize_responses.jsonl

This lets `filtering.py` (which reads those files unchanged) run without
modification.

Config keys:
    openai_api_key       str   required
    openai_model         str   default "gpt-4o"
    output_dir           str   required
    dataset_path         str   required
    image_sampling_rate  int   default 3
    min_traj_len         int   default 10
    max_traj_len         int   default 30
    request_delay        float default 0.5
    save_interval        int   default 50
    max_workers          int   default 4  (parallel describe calls)
    datasets             list  optional filter (e.g. ["recon", "sacson"])
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Path helpers (mirrors cast.data.utils.common without importing it)
# ---------------------------------------------------------------------------

def _get_trajectory_paths(dataset_path: str, datasets: Optional[List[str]] = None) -> List[str]:
    paths = glob(dataset_path + "/**/traj_data.pkl", recursive=True)
    paths = [p.replace("/traj_data.pkl", "") for p in sorted(paths)]
    if datasets:
        paths = [p for p in paths if any(ds in p for ds in datasets)]
    return paths


def _load_image_paths(traj_path: str) -> List[str]:
    return sorted(
        glob(traj_path + "/*.jpg"),
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
    )


def _describe_output_path(config: dict) -> str:
    return os.path.join(
        config["output_dir"], "hindsight", "hindsight_describe",
        "hindsight_describe_responses.jsonl"
    )


def _summarize_output_path(config: dict) -> str:
    return os.path.join(
        config["output_dir"], "hindsight", "hindsight_summarize",
        "hindsight_summarize_responses.jsonl"
    )


# ---------------------------------------------------------------------------
# GPT-4o call helpers
# ---------------------------------------------------------------------------

def _patch_schema(schema: dict) -> dict:
    """Recursively add 'additionalProperties': false to all object nodes.

    OpenAI's structured output (json_schema format) requires every object in
    the schema to have additionalProperties set to false.
    """
    import copy
    schema = copy.deepcopy(schema)

    def _walk(node):
        if not isinstance(node, dict):
            return
        if node.get("type") == "object":
            node.setdefault("additionalProperties", False)
            if "properties" in node:
                # Ensure every property key appears in required (gpt-5-mini strict mode)
                all_keys = list(node["properties"].keys())
                node["required"] = all_keys
                for v in node["properties"].values():
                    _walk(v)
        if node.get("type") == "array" and "items" in node:
            _walk(node["items"])
        # Handle anyOf / oneOf / allOf
        for key in ("anyOf", "oneOf", "allOf"):
            if key in node:
                for sub in node[key]:
                    _walk(sub)

    _walk(schema)
    return schema


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _b64_compressed(path: str, quality: int = 75) -> str:
    """Re-encode image at lower JPEG quality to reduce batch file sizes (~3KB vs 7KB)."""
    from PIL import Image
    import io as _io
    with Image.open(path) as img:
        buf = _io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def _call_gpt4o_vision(
    client,
    model: str,
    prompt: str,
    image_paths: List[str],
    schema: dict,
    max_retries: int = 3,
    retry_delay: float = 5.0,
) -> dict:
    """Call GPT-4o with text + images, return parsed JSON dict."""
    content = [{"type": "input_text", "text": prompt}]
    for p in image_paths:
        mime = "image/png" if p.lower().endswith(".png") else "image/jpeg"
        content.append({
            "type": "input_image",
            "image_url": f"data:{mime};base64,{_b64(p)}",
        })

    # OpenAI structured output requires additionalProperties: false at every object level
    patched_schema = _patch_schema(schema)

    last_exc = None
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=[{"role": "user", "content": content}],
                text={"format": {"type": "json_schema", "name": "hindsight_response", "schema": patched_schema}},
            )
            return json.loads(response.output_text)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))
    raise RuntimeError(f"GPT-4o call failed after {max_retries} attempts: {last_exc}")


def _call_gpt4o_text(
    client,
    model: str,
    prompt: str,
    schema: dict,
    max_retries: int = 3,
    retry_delay: float = 5.0,
) -> dict:
    """Text-only GPT-4o call, returns parsed JSON dict."""
    patched_schema = _patch_schema(schema)

    last_exc = None
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
                text={"format": {"type": "json_schema", "name": "hindsight_summary", "schema": patched_schema}},
            )
            return json.loads(response.output_text)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))
    raise RuntimeError(f"GPT-4o text call failed after {max_retries} attempts: {last_exc}")


# ---------------------------------------------------------------------------
# Step 1: hindsight_describe
# ---------------------------------------------------------------------------

def hindsight_describe_openai(config: dict) -> None:
    """Pairwise frame description using GPT-4o (Responses API).

    Skips frames already present in the output file to allow resuming.
    """
    from openai import OpenAI

    api_key = config["openai_api_key"]
    model = config.get("openai_model", "gpt-4o")
    sampling_rate = config.get("image_sampling_rate", 3)
    request_delay = config.get("request_delay", 0.5)
    save_interval = config.get("save_interval", 50)
    max_workers = config.get("max_workers", 4)
    datasets = config.get("datasets", None)

    # Load prompts/schemas
    describe_prompt_path = config.get(
        "hindsight_describe_prompt",
        os.path.join(os.path.dirname(__file__), "..", "..", "cast", "data", "prompts", "hindsight_describe_prompt.txt")
    )
    describe_schema_path = config.get(
        "hindsight_describe_schema",
        os.path.join(os.path.dirname(__file__), "..", "..", "cast", "data", "schemas", "hindsight_describe_schema.json")
    )
    # Resolve relative to CAST root if needed
    cast_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if not os.path.exists(describe_prompt_path):
        describe_prompt_path = os.path.join(cast_root, "cast", "data", "prompts", "hindsight_describe_prompt.txt")
    if not os.path.exists(describe_schema_path):
        describe_schema_path = os.path.join(cast_root, "cast", "data", "schemas", "hindsight_describe_schema.json")

    with open(describe_prompt_path) as f:
        base_prompt = f.read()
    with open(describe_schema_path) as f:
        schema = json.load(f)

    out_path = _describe_output_path(config)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Load already-processed paths to allow resume
    done_paths: set = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    if rec.get("path"):
                        done_paths.add(rec["path"])
        print(f"[hindsight_describe] Resuming — {len(done_paths)} frames already done.")

    # Build work list: (current_img_path, previous_img_path)
    traj_paths = _get_trajectory_paths(config["dataset_path"], datasets)
    print(f"[hindsight_describe] {len(traj_paths)} trajectories to process.")

    work: List[Tuple[str, str]] = []
    for traj_path in traj_paths:
        img_paths = _load_image_paths(traj_path)[::sampling_rate]
        for idx in range(1, len(img_paths)):
            curr = img_paths[idx]
            if curr not in done_paths:
                work.append((curr, img_paths[idx - 1]))

    print(f"[hindsight_describe] {len(work)} frame pairs to process.")
    if not work:
        print("[hindsight_describe] Nothing to do.")
        return

    client = OpenAI(api_key=api_key)
    out_f = open(out_path, "a")
    written = 0
    errors = 0

    def _process_pair(pair: Tuple[str, str]) -> Optional[dict]:
        curr_path, prev_path = pair
        prompt = base_prompt.format(path=curr_path)
        result = _call_gpt4o_vision(client, model, prompt, [curr_path, prev_path], schema)
        # Ensure path field is set correctly
        result["path"] = curr_path
        return result

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_pair, pair): pair for pair in work}
        for i, future in enumerate(as_completed(futures)):
            pair = futures[future]
            try:
                rec = future.result()
                out_f.write(json.dumps(rec) + "\n")
                written += 1
                if written % save_interval == 0:
                    out_f.flush()
                    print(f"  [describe] {written}/{len(work)} done, {errors} errors", flush=True)
            except Exception as exc:
                errors += 1
                print(f"  [describe error] {pair[0]}: {exc}")

            if request_delay > 0 and i % max_workers == 0:
                time.sleep(request_delay)

    out_f.flush()
    out_f.close()
    print(f"[hindsight_describe] Done. Written: {written}, errors: {errors}")
    print(f"  Output: {out_path}")


# ---------------------------------------------------------------------------
# Step 2: hindsight_summarize
# ---------------------------------------------------------------------------

def hindsight_summarize_openai(config: dict) -> None:
    """Chunk descriptions into trajectory-level instructions using GPT-4o."""
    from openai import OpenAI
    from cast.data.utils.common import formats

    api_key = config["openai_api_key"]
    model = config.get("openai_model", "gpt-4o")
    min_traj_len = config.get("min_traj_len", 10)
    max_traj_len = config.get("max_traj_len", 30)
    request_delay = config.get("request_delay", 0.5)
    save_interval = config.get("save_interval", 50)
    datasets = config.get("datasets", None)

    summarize_prompt_path = config.get(
        "hindsight_summarize_prompt",
        os.path.join(os.path.dirname(__file__), "..", "..", "cast", "data", "prompts", "hindsight_summarize_prompt.txt")
    )
    summarize_schema_path = config.get(
        "hindsight_summarize_schema",
        os.path.join(os.path.dirname(__file__), "..", "..", "cast", "data", "schemas", "hindsight_summarize_schema.json")
    )
    cast_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if not os.path.exists(summarize_prompt_path):
        summarize_prompt_path = os.path.join(cast_root, "cast", "data", "prompts", "hindsight_summarize_prompt.txt")
    if not os.path.exists(summarize_schema_path):
        summarize_schema_path = os.path.join(cast_root, "cast", "data", "schemas", "hindsight_summarize_schema.json")

    with open(summarize_prompt_path) as f:
        base_prompt = f.read()
    with open(summarize_schema_path) as f:
        schema = json.load(f)

    # Load describe outputs
    describe_path = _describe_output_path(config)
    if not os.path.exists(describe_path):
        raise FileNotFoundError(
            f"hindsight_describe output not found at {describe_path}. "
            "Run hindsight_describe_openai first."
        )

    # Build describe lookup: traj_path → sorted list of (image_description, path)
    describe_by_traj: Dict[str, List[Tuple[str, str]]] = {}
    with open(describe_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            p = rec.get("path", "")
            if not p:
                continue
            traj = os.path.normpath(os.path.dirname(p))
            describe_by_traj.setdefault(traj, []).append((rec["image_description"], p))

    # Sort each trajectory's entries by frame index
    for traj in describe_by_traj:
        describe_by_traj[traj].sort(
            key=lambda x: int(os.path.splitext(os.path.basename(x[1]))[0])
        )

    out_path = _summarize_output_path(config)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Resume: load already-processed unique_ids
    done_ids: set = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    if rec.get("unique_id"):
                        done_ids.add(rec["unique_id"])
        print(f"[hindsight_summarize] Resuming — {len(done_ids)} chunks already done.")

    # Build chunk work list
    traj_paths = _get_trajectory_paths(config["dataset_path"], datasets)
    chunks: List[Tuple[str, str, List[Tuple[str, str]]]] = []  # (unique_id, prompt, descriptions)

    for traj_path in traj_paths:
        traj_norm = os.path.normpath(traj_path)
        descriptions = describe_by_traj.get(traj_norm, [])
        if not descriptions:
            continue

        total = len(descriptions)
        i = 0
        while i < total:
            traj_len = random.randint(min_traj_len, max_traj_len)
            chunk = descriptions[i: i + traj_len]
            if not chunk:
                break

            start_frame = int(os.path.splitext(os.path.basename(chunk[0][1]))[0])
            end_frame   = int(os.path.splitext(os.path.basename(chunk[-1][1]))[0])
            unique_id = f"{os.path.basename(traj_path)}_start_{start_frame}_end_{end_frame}"

            if unique_id not in done_ids:
                joined = "".join(f"{j+1}. {d}\n" for j, (d, _) in enumerate(chunk))
                prompt = base_prompt.format(
                    instructions=joined,
                    unique_id=unique_id,
                    formats=formats,
                )
                chunks.append((unique_id, prompt, chunk))

            i += traj_len

    print(f"[hindsight_summarize] {len(chunks)} chunks to process.")
    if not chunks:
        print("[hindsight_summarize] Nothing to do.")
        return

    client = OpenAI(api_key=api_key)
    out_f = open(out_path, "a")
    written = 0
    errors = 0

    for i, (unique_id, prompt, _) in enumerate(chunks):
        try:
            rec = _call_gpt4o_text(client, model, prompt, schema)
            rec["unique_id"] = unique_id   # ensure it's set even if model omits it
            out_f.write(json.dumps(rec) + "\n")
            written += 1
            if written % save_interval == 0:
                out_f.flush()
                print(f"  [summarize] {written}/{len(chunks)} done, {errors} errors", flush=True)
        except Exception as exc:
            errors += 1
            print(f"  [summarize error] {unique_id}: {exc}")

        if request_delay > 0:
            time.sleep(request_delay)

    out_f.flush()
    out_f.close()
    print(f"[hindsight_summarize] Done. Written: {written}, errors: {errors}")
    print(f"  Output: {out_path}")


# ---------------------------------------------------------------------------
# Batch API helpers
# ---------------------------------------------------------------------------

_BATCH_SIZE = 12_000  # conservative: ~9KB/request × 12k = ~108MB < 200MB OpenAI limit


def _path_to_custom_id(path: str) -> str:
    """Stable 32-char custom_id from an image path (SHA-1 hex prefix)."""
    return hashlib.sha1(path.encode()).hexdigest()[:32]


def _build_describe_batch_request(
    curr_path: str,
    prev_path: str,
    prompt_template: str,
    schema: dict,
    model: str,
) -> dict:
    """Build one OpenAI Batch API JSONL record for the describe step."""
    prompt = prompt_template.format(path=curr_path)
    content = [{"type": "input_text", "text": prompt}]
    for p in (curr_path, prev_path):
        content.append({
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{_b64_compressed(p)}",
        })
    return {
        "custom_id": _path_to_custom_id(curr_path),
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "input": [{"role": "user", "content": content}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "hindsight_response",
                    "schema": _patch_schema(schema),
                }
            },
        },
    }


def _build_summarize_batch_request(
    unique_id: str,
    prompt: str,
    schema: dict,
    model: str,
) -> dict:
    """Build one OpenAI Batch API JSONL record for the summarize step."""
    return {
        "custom_id": unique_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "hindsight_summary",
                    "schema": _patch_schema(schema),
                }
            },
        },
    }


def _submit_batches(
    client,
    batch_records: List[dict],
    label: str,
    staging_dir: Optional[str] = None,
) -> List[dict]:
    """Upload and submit batches of up to _BATCH_SIZE requests. Returns list of batch metadata.

    If staging_dir is provided, each chunk is written there first so a failed
    upload doesn't lose the encoding work — re-run and it will reuse saved files.
    """
    submitted = []
    chunks = [batch_records[i:i + _BATCH_SIZE] for i in range(0, len(batch_records), _BATCH_SIZE)]
    print(f"[{label}] Submitting {len(batch_records)} requests in {len(chunks)} batch(es).")
    for idx, chunk in enumerate(chunks):
        # Write chunk to staging file (reuse if already exists)
        if staging_dir:
            os.makedirs(staging_dir, exist_ok=True)
            chunk_path = os.path.join(staging_dir, f"{label}_chunk_{idx:03d}.jsonl")
            if not os.path.exists(chunk_path):
                with open(chunk_path, "w") as f:
                    for r in chunk:
                        f.write(json.dumps(r) + "\n")
                print(f"  Saved chunk {idx+1} to {chunk_path}", flush=True)
        else:
            import tempfile as _tmp
            with _tmp.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tmp:
                for r in chunk:
                    tmp.write(json.dumps(r) + "\n")
                chunk_path = tmp.name

        try:
            with open(chunk_path, "rb") as fh:
                file_obj = client.files.create(file=fh, purpose="batch")
        finally:
            if not staging_dir:
                os.remove(chunk_path)

        batch = client.batches.create(
            input_file_id=file_obj.id,
            endpoint="/v1/responses",
            completion_window="24h",
        )
        print(f"  Chunk {idx+1}/{len(chunks)}: file={file_obj.id}  batch={batch.id}  status={batch.status}", flush=True)
        submitted.append({
            "batch_id": batch.id,
            "input_file_id": file_obj.id,
            "n_requests": len(chunk),
            "chunk_path": chunk_path if staging_dir else None,
        })
    return submitted


def _poll_and_download(client, batches_meta: List[dict], label: str, poll_interval: int = 60) -> str:
    """Poll all batches until complete, download and concatenate output content."""
    pending = {m["batch_id"]: m for m in batches_meta}
    all_output_lines = []

    while pending:
        for batch_id in list(pending.keys()):
            batch = client.batches.retrieve(batch_id)
            counts = batch.request_counts
            print(
                f"  [{label}] {batch_id}: {batch.status}  "
                f"done={counts.completed}/{counts.total}  failed={counts.failed}",
                flush=True,
            )
            if batch.status in ("completed", "failed", "expired", "cancelled"):
                if batch.status == "completed" and batch.output_file_id:
                    content = client.files.content(batch.output_file_id).text
                    all_output_lines.append(content)
                elif batch.status != "completed":
                    print(f"  [{label}] WARNING: batch {batch_id} ended with status={batch.status}")
                del pending[batch_id]

        if pending:
            print(f"  [{label}] {len(pending)} batch(es) still running. Waiting {poll_interval}s…", flush=True)
            time.sleep(poll_interval)

    return "\n".join(all_output_lines)


def _parse_batch_output_text(raw_output: str) -> List[dict]:
    """Parse raw batch JSONL output into list of (custom_id, parsed_body) tuples."""
    results = []
    for line in raw_output.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            result = json.loads(line)
            custom_id = result.get("custom_id", "")
            if result.get("error"):
                print(f"  [batch parse] API error for {custom_id}: {result['error']}")
                continue
            body = result["response"]["body"]
            output_text = None
            if "output" in body and body["output"]:
                for out_item in body["output"]:
                    for content_item in out_item.get("content", []):
                        if content_item.get("type") == "output_text" and "text" in content_item:
                            output_text = content_item["text"]
                            break
                        elif "text" in content_item:
                            output_text = content_item["text"]
                            break
                    if output_text:
                        break
            if output_text is None and "output_text" in body:
                output_text = body["output_text"]
            if output_text is None:
                raise ValueError(f"No output text — body keys: {list(body.keys())}")
            parsed = json.loads(output_text)
            results.append((custom_id, parsed))
        except Exception as exc:
            print(f"  [batch parse] Failed for line: {exc}")
    return results


# ---------------------------------------------------------------------------
# Batch describe step
# ---------------------------------------------------------------------------

def hindsight_describe_batch(config: dict, poll_interval: int = 60) -> None:
    """Submit all describe requests via OpenAI Batch API and wait for results."""
    from openai import OpenAI

    api_key = config["openai_api_key"]
    model = config.get("openai_model", "gpt-4o")
    sampling_rate = config.get("image_sampling_rate", 3)
    datasets = config.get("datasets", None)

    describe_prompt_path = config.get("hindsight_describe_prompt", "")
    describe_schema_path = config.get("hindsight_describe_schema", "")
    cast_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if not os.path.exists(describe_prompt_path):
        describe_prompt_path = os.path.join(cast_root, "cast", "data", "prompts", "hindsight_describe_prompt.txt")
    if not os.path.exists(describe_schema_path):
        describe_schema_path = os.path.join(cast_root, "cast", "data", "schemas", "hindsight_describe_schema.json")

    with open(describe_prompt_path) as f:
        base_prompt = f.read()
    with open(describe_schema_path) as f:
        schema = json.load(f)

    out_path = _describe_output_path(config)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    submission_path = out_path.replace(".jsonl", "_batch_submission.json")

    # Load already-done paths
    done_paths: set = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                rec = json.loads(line.strip()) if line.strip() else None
                if rec and rec.get("path"):
                    done_paths.add(rec["path"])
    print(f"[describe_batch] {len(done_paths)} frames already done — will skip.")

    # Build custom_id → path mapping (needed for output parsing)
    traj_paths = _get_trajectory_paths(config["dataset_path"], datasets)
    work: List[Tuple[str, str]] = []
    id_to_path: Dict[str, str] = {}
    for traj_path in traj_paths:
        img_paths = _load_image_paths(traj_path)[::sampling_rate]
        for idx in range(1, len(img_paths)):
            curr = img_paths[idx]
            if curr not in done_paths:
                work.append((curr, img_paths[idx - 1]))
                id_to_path[_path_to_custom_id(curr)] = curr

    print(f"[describe_batch] {len(work)} frame pairs to submit.")
    if not work:
        print("[describe_batch] Nothing to do.")
        return

    client = OpenAI(api_key=api_key)

    # Build or resume batch submission
    if os.path.exists(submission_path):
        print(f"[describe_batch] Resuming from existing submission: {submission_path}")
        with open(submission_path) as f:
            submission = json.load(f)
        batches_meta = submission["batches"]
        id_to_path.update(submission.get("id_to_path", {}))
    else:
        print(f"[describe_batch] Building {len(work)} batch requests (encoding images)…")
        batch_records = []
        for i, (curr, prev) in enumerate(work):
            try:
                rec = _build_describe_batch_request(curr, prev, base_prompt, schema, model)
                batch_records.append(rec)
            except Exception as exc:
                print(f"  [describe_batch] encode error {curr}: {exc}")
            if (i + 1) % 5000 == 0:
                print(f"  encoded {i+1}/{len(work)}…", flush=True)

        staging_dir = os.path.join(os.path.dirname(out_path), "batch_staging")
        batches_meta = _submit_batches(client, batch_records, "describe", staging_dir=staging_dir)
        submission = {"batches": batches_meta, "id_to_path": id_to_path, "staging_dir": staging_dir}
        with open(submission_path, "w") as f:
            json.dump(submission, f)
        print(f"[describe_batch] Submission saved to {submission_path}")

    # Poll and retrieve
    print(f"[describe_batch] Polling {len(batches_meta)} batch(es)…")
    raw_output = _poll_and_download(client, batches_meta, "describe", poll_interval)

    # Parse and write output
    parsed = _parse_batch_output_text(raw_output)
    print(f"[describe_batch] {len(parsed)} responses received.")

    with open(out_path, "a") as out_f:
        written = 0
        for custom_id, rec in parsed:
            path = id_to_path.get(custom_id, "")
            if not path:
                continue
            rec["path"] = path
            out_f.write(json.dumps(rec) + "\n")
            written += 1
        out_f.flush()

    print(f"[describe_batch] Done. Written: {written}")
    print(f"  Output: {out_path}")

    # Clean up submission file
    if os.path.exists(submission_path):
        os.remove(submission_path)


# ---------------------------------------------------------------------------
# Batch summarize step
# ---------------------------------------------------------------------------

def hindsight_summarize_batch(config: dict, poll_interval: int = 60) -> None:
    """Submit all summarize requests via OpenAI Batch API and wait for results."""
    from openai import OpenAI
    from cast.data.utils.common import formats

    api_key = config["openai_api_key"]
    model = config.get("openai_model", "gpt-4o")
    min_traj_len = config.get("min_traj_len", 10)
    max_traj_len = config.get("max_traj_len", 30)
    datasets = config.get("datasets", None)

    summarize_prompt_path = config.get("hindsight_summarize_prompt", "")
    summarize_schema_path = config.get("hindsight_summarize_schema", "")
    cast_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if not os.path.exists(summarize_prompt_path):
        summarize_prompt_path = os.path.join(cast_root, "cast", "data", "prompts", "hindsight_summarize_prompt.txt")
    if not os.path.exists(summarize_schema_path):
        summarize_schema_path = os.path.join(cast_root, "cast", "data", "schemas", "hindsight_summarize_schema.json")

    with open(summarize_prompt_path) as f:
        base_prompt = f.read()
    with open(summarize_schema_path) as f:
        schema = json.load(f)

    describe_path = _describe_output_path(config)
    if not os.path.exists(describe_path):
        raise FileNotFoundError(f"hindsight_describe output not found at {describe_path}.")

    # Build describe lookup
    describe_by_traj: Dict[str, List[Tuple[str, str]]] = {}
    with open(describe_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            p = rec.get("path", "")
            if not p:
                continue
            traj = os.path.normpath(os.path.dirname(p))
            describe_by_traj.setdefault(traj, []).append((rec["image_description"], p))
    for traj in describe_by_traj:
        describe_by_traj[traj].sort(
            key=lambda x: int(os.path.splitext(os.path.basename(x[1]))[0])
        )

    out_path = _summarize_output_path(config)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    submission_path = out_path.replace(".jsonl", "_batch_submission.json")

    done_ids: set = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                rec = json.loads(line.strip()) if line.strip() else None
                if rec and rec.get("unique_id"):
                    done_ids.add(rec["unique_id"])
    print(f"[summarize_batch] {len(done_ids)} chunks already done — will skip.")

    traj_paths = _get_trajectory_paths(config["dataset_path"], datasets)
    chunks: List[Tuple[str, str]] = []  # (unique_id, prompt)

    for traj_path in traj_paths:
        traj_norm = os.path.normpath(traj_path)
        descriptions = describe_by_traj.get(traj_norm, [])
        if not descriptions:
            continue
        total = len(descriptions)
        i = 0
        while i < total:
            traj_len = random.randint(min_traj_len, max_traj_len)
            chunk = descriptions[i: i + traj_len]
            if not chunk:
                break
            start_frame = int(os.path.splitext(os.path.basename(chunk[0][1]))[0])
            end_frame   = int(os.path.splitext(os.path.basename(chunk[-1][1]))[0])
            unique_id = f"{os.path.basename(traj_path)}_start_{start_frame}_end_{end_frame}"
            if unique_id not in done_ids:
                joined = "".join(f"{j+1}. {d}\n" for j, (d, _) in enumerate(chunk))
                prompt = base_prompt.format(
                    instructions=joined,
                    unique_id=unique_id,
                    formats=formats,
                )
                chunks.append((unique_id, prompt))
            i += traj_len

    print(f"[summarize_batch] {len(chunks)} chunks to submit.")
    if not chunks:
        print("[summarize_batch] Nothing to do.")
        return

    client = OpenAI(api_key=api_key)

    if os.path.exists(submission_path):
        print(f"[summarize_batch] Resuming from existing submission: {submission_path}")
        with open(submission_path) as f:
            submission = json.load(f)
        batches_meta = submission["batches"]
    else:
        batch_records = [
            _build_summarize_batch_request(uid, prompt, schema, model)
            for uid, prompt in chunks
        ]
        batches_meta = _submit_batches(client, batch_records, "summarize")
        submission = {"batches": batches_meta}
        with open(submission_path, "w") as f:
            json.dump(submission, f)
        print(f"[summarize_batch] Submission saved to {submission_path}")

    print(f"[summarize_batch] Polling {len(batches_meta)} batch(es)…")
    raw_output = _poll_and_download(client, batches_meta, "summarize", poll_interval)

    parsed = _parse_batch_output_text(raw_output)
    print(f"[summarize_batch] {len(parsed)} responses received.")

    with open(out_path, "a") as out_f:
        written = 0
        for unique_id, rec in parsed:
            rec["unique_id"] = unique_id
            out_f.write(json.dumps(rec) + "\n")
            written += 1
        out_f.flush()

    print(f"[summarize_batch] Done. Written: {written}")
    print(f"  Output: {out_path}")

    if os.path.exists(submission_path):
        os.remove(submission_path)


# ---------------------------------------------------------------------------
# Combined entry point
# ---------------------------------------------------------------------------

def run_hindsight_openai(config: dict) -> None:
    """Run both hindsight steps using GPT-4o."""
    print("=" * 70)
    print("Step 1/2: hindsight_describe (pairwise frame descriptions)")
    print("=" * 70)
    hindsight_describe_openai(config)

    print()
    print("=" * 70)
    print("Step 2/2: hindsight_summarize (trajectory-level instructions)")
    print("=" * 70)
    hindsight_summarize_openai(config)
