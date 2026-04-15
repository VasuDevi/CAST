"""GPT-4o / gpt-5-mini backend for unsafe counterfactual generation.

Supports two execution modes:
  synchronous  — one client.responses.create() call per record (default, good for small tests)
  batch        — OpenAI Batch API with /v1/responses endpoint (50% cheaper, async, for full runs)

Batch API flow:
  1. build_batch_jsonl()     — encode all records → JSONL bytes
  2. submit_batch()          — upload file + create batch job → returns batch_id
  3. poll_batch()            — blocks until complete (or raises on failure)
  4. collect_batch_results() — download output file → {custom_id: parsed_dict}
"""
import base64
import copy
import io
import json
import time


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _patch_schema(schema: dict) -> dict:
    """Recursively add additionalProperties:false and fill required[] for all objects.
    Required by gpt-5-mini strict structured output."""
    schema = copy.deepcopy(schema)

    def _walk(node):
        if not isinstance(node, dict):
            return
        if node.get("type") == "object":
            node["additionalProperties"] = False
            if "properties" in node:
                node["required"] = list(node["properties"].keys())
                for v in node["properties"].values():
                    _walk(v)
        if node.get("type") == "array" and "items" in node:
            _walk(node["items"])
        for key in ("anyOf", "oneOf", "allOf"):
            for sub in node.get(key, []):
                _walk(sub)

    _walk(schema)
    return schema


def _build_input_msgs(
    prompt: str,
    image_paths: list,
    system_prompt: str = "",
    describe_prompt: str = "",
) -> list:
    """Build the input message list (shared between sync and batch)."""
    user_content = []
    if describe_prompt:
        user_content.append({"type": "input_text", "text": describe_prompt})
    user_content.append({"type": "input_text", "text": prompt})
    for img_path in image_paths:
        b64 = _encode_image(img_path)
        user_content.append({
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{b64}",
        })

    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_content})
    return msgs


# ---------------------------------------------------------------------------
# Synchronous single-call (small test runs)
# ---------------------------------------------------------------------------

def call_gpt4o_unsafe(
    prompt: str,
    image_paths: list,
    schema: dict,
    api_key: str,
    model: str = "gpt-5-mini",
    max_retries: int = 3,
    retry_delay: float = 5.0,
    system_prompt: str = "",
    describe_prompt: str = "",
) -> dict:
    """Single synchronous Responses API call.

    Args:
        prompt: Formatted task prompt string.
        image_paths: Ordered list of local image file paths.
        schema: JSON schema dict for structured output.
        api_key: OpenAI API key.
        model: Model name (default gpt-5-mini).
        max_retries: Retry attempts on transient errors.
        retry_delay: Seconds between retries.
        system_prompt: System role prompt. Empty = omit.
        describe_prompt: Scene analysis protocol prompt. Empty = omit.

    Returns:
        Parsed response dict matching the schema.
    """
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    input_msgs = _build_input_msgs(prompt, image_paths, system_prompt, describe_prompt)
    patched = _patch_schema(schema)

    last_exc = None
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=input_msgs,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "cf_unsafe_response",
                        "schema": patched,
                        "strict": True,
                    }
                },
            )
            return json.loads(response.output_text)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                print(f"  [openai] attempt {attempt + 1} failed: {exc}. Retrying in {retry_delay}s...")
                time.sleep(retry_delay)

    raise RuntimeError(f"GPT call failed after {max_retries} attempts: {last_exc}")


# ---------------------------------------------------------------------------
# Batch API  (/v1/responses endpoint)
# ---------------------------------------------------------------------------

def build_batch_request(
    custom_id: str,
    prompt: str,
    image_paths: list,
    schema: dict,
    model: str = "gpt-5-mini",
    system_prompt: str = "",
    describe_prompt: str = "",
) -> dict:
    """Build a single batch request line (dict, not yet serialised).

    The dict format matches what OpenAI expects in the batch JSONL:
        {"custom_id": "...", "method": "POST", "url": "/v1/responses", "body": {...}}
    """
    input_msgs = _build_input_msgs(prompt, image_paths, system_prompt, describe_prompt)
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "input": input_msgs,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "cf_unsafe_response",
                    "schema": _patch_schema(schema),
                    "strict": True,
                }
            },
        },
    }


def _submit_one_batch(
    client,
    requests: list[dict],
    chunk_idx: int,
    completion_window: str = "24h",
    metadata: dict | None = None,
) -> str:
    """Upload one chunk and create one batch job. Returns batch_id."""
    jsonl_bytes = "\n".join(json.dumps(r) for r in requests).encode("utf-8")
    file_obj = io.BytesIO(jsonl_bytes)
    file_obj.name = f"cf_unsafe_batch_{chunk_idx:04d}.jsonl"

    print(f"  [chunk {chunk_idx}] Uploading {len(requests)} requests ({len(jsonl_bytes)//1024} KB)...")
    uploaded = client.files.create(file=file_obj, purpose="batch")
    print(f"  [chunk {chunk_idx}] File uploaded: {uploaded.id}")

    batch_kwargs = dict(
        input_file_id=uploaded.id,
        endpoint="/v1/responses",
        completion_window=completion_window,
    )
    if metadata:
        batch_kwargs["metadata"] = metadata

    batch = client.batches.create(**batch_kwargs)
    print(f"  [chunk {chunk_idx}] Batch created: {batch.id}  status={batch.status}")
    return batch.id


def submit_batch(
    requests: list[dict],
    api_key: str,
    completion_window: str = "24h",
    metadata: dict | None = None,
    chunk_size: int = 2000,
    max_file_bytes: int = 190 * 1024 * 1024,  # 190 MB hard limit (OpenAI cap is 200 MB)
) -> list[str]:
    """Upload requests as one or more batch jobs.

    Splits first by byte size (max_file_bytes) then by request count (chunk_size),
    whichever limit is hit first.  This handles large base64-image requests that
    exceed the OpenAI 200 MB per-batch-file ceiling even with few requests.

    Args:
        requests: List of dicts from build_batch_request().
        api_key: OpenAI API key.
        completion_window: "24h" (only valid value currently).
        metadata: Optional dict attached to each batch job.
        chunk_size: Max requests per chunk (default 2000).
        max_file_bytes: Max serialised bytes per chunk (default 190 MB).

    Returns:
        List of batch_ids — one per chunk.
    """
    import json as _json
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    # Build chunks respecting both limits
    chunks: list[list[dict]] = []
    current_chunk: list[dict] = []
    current_bytes = 0

    for req in requests:
        serialised = _json.dumps(req).encode("utf-8")
        req_bytes = len(serialised) + 1  # +1 for newline

        # Start a new chunk if adding this request would exceed either limit
        if current_chunk and (
            current_bytes + req_bytes > max_file_bytes
            or len(current_chunk) >= chunk_size
        ):
            chunks.append(current_chunk)
            current_chunk = []
            current_bytes = 0

        current_chunk.append(req)
        current_bytes += req_bytes

    if current_chunk:
        chunks.append(current_chunk)

    total_mb = sum(
        sum(len(_json.dumps(r).encode()) for r in c) for c in chunks
    ) / (1024 * 1024)
    print(
        f"  Splitting {len(requests)} requests into {len(chunks)} chunk(s) "
        f"(≤{chunk_size} req, ≤{max_file_bytes//1024//1024} MB each; "
        f"total ~{total_mb:.0f} MB)."
    )

    batch_ids = []
    for idx, chunk in enumerate(chunks):
        bid = _submit_one_batch(client, chunk, idx, completion_window, metadata)
        batch_ids.append(bid)

    return batch_ids


def poll_batch(
    batch_ids: list[str] | str,
    api_key: str,
    poll_interval: int = 30,
    timeout: int = 86400,
) -> list:
    """Block until all batch jobs complete or fail.

    Args:
        batch_ids: ID or list of IDs returned by submit_batch().
        api_key: OpenAI API key.
        poll_interval: Seconds between status checks.
        timeout: Max seconds to wait before raising TimeoutError.

    Returns:
        List of completed batch objects.

    Raises:
        RuntimeError: If any batch status is failed/cancelled/expired.
        TimeoutError: If timeout exceeded.
    """
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    if isinstance(batch_ids, str):
        batch_ids = [batch_ids]

    pending = set(batch_ids)
    done_batches = {}
    elapsed = 0

    while elapsed < timeout:
        still_pending = set()
        for bid in pending:
            batch = client.batches.retrieve(bid)
            status = batch.status
            counts = batch.request_counts
            print(
                f"  [{elapsed//60:02d}m] {bid}  status={status}  "
                f"completed={counts.completed}/{counts.total}  failed={counts.failed}"
            )
            if status == "completed":
                done_batches[bid] = batch
            elif status in ("failed", "cancelled", "expired"):
                raise RuntimeError(f"Batch {bid} ended with status={status}")
            else:
                still_pending.add(bid)

        pending = still_pending
        if not pending:
            print(f"  All {len(done_batches)} batches completed.")
            return [done_batches[bid] for bid in batch_ids]

        time.sleep(poll_interval)
        elapsed += poll_interval

    raise TimeoutError(f"Batches {pending} did not complete within {timeout}s")


def collect_batch_results(
    batches: list | object,
    api_key: str,
) -> dict[str, dict]:
    """Download and parse output from one or more completed batch objects.

    Returns {custom_id: parsed_response_dict}.
    Records that errored get {"_error": "<message>"} as their value.
    """
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    if not isinstance(batches, list):
        batches = [batches]

    results = {}
    for batch in batches:
        output_file_id = batch.output_file_id
        if not output_file_id:
            print(f"  [warn] Batch {batch.id} has no output_file_id, skipping")
            continue

        content = client.files.content(output_file_id).text
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj.get("custom_id", "<unknown>")
            error = obj.get("error")
            if error:
                results[cid] = {"_error": str(error)}
                continue
            # Find the "message" item in output[]
            # (reasoning models return output[0]=reasoning, output[1]=message)
            try:
                body = obj["response"]["body"]
                output_text = None
                for item in body.get("output", []):
                    if item.get("type") == "message":
                        output_text = item["content"][0]["text"]
                        break
                if output_text is None:
                    raise KeyError("no message item in output")
                results[cid] = json.loads(output_text)
            except Exception as exc:
                results[cid] = {"_error": f"parse error: {exc}  raw={str(obj)[:200]}"}

    return results
