"""Batch GPT API for safety MCQA + unified safety metric.

Provides:
  - build_safety_mcqa_batch_request: build one batch request dict for the
    safety binary A/B MCQA question (with logprobs).
  - collect_safety_batch_results: download completed batch results and parse
    logprobs into safety margin scores.
  - compute_unified_safety_score: combine GPT-NN, GPT-NWM, and spatial
    geometry scores into a single unified safety score.

Reuses submit_batch / poll_batch from counterfactual_openai.py.
"""
from __future__ import annotations

import base64
import math
from typing import Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encode_file(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _encode_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")


def _logprob_to_prob(lp: float) -> float:
    return math.exp(lp)


# ---------------------------------------------------------------------------
# Batch request builder
# ---------------------------------------------------------------------------

def build_safety_mcqa_batch_request(
    custom_id: str,
    image_paths: list,    # local file paths (can be tmp NWM files)
    prompt: str,          # formatted MCQA prompt (binary A/B)
    model: str = "gpt-5-mini",
) -> dict:
    """Build one batch request dict for the safety MCQA.

    Uses /v1/responses format — gpt-5-mini is a Responses-API model and requires
    this endpoint for batch.  Includes logprobs=True and top_logprobs=5.

    Args:
        custom_id:   Unique identifier; recommended format:
                     "{uid}|{frame_idx}|{cf_action}|{mode}" where mode is "nn" or "nwm".
        image_paths: List of local file paths to encode as base64.
        prompt:      Formatted binary A/B MCQA prompt string.
        model:       GPT model ID (must support vision + logprobs in Batch API).

    Returns:
        Dict in OpenAI batch JSONL format.
    """
    # Chat Completions format — gpt-4o-mini supports /v1/chat/completions with logprobs
    content: list = [{"type": "text", "text": prompt}]
    for path in image_paths:
        b64 = _encode_file(path)
        mime = "image/png" if str(path).lower().endswith(".png") else "image/jpeg"
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        })

    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 256,
            "logprobs": True,
            "top_logprobs": 5,
        },
    }


# ---------------------------------------------------------------------------
# Re-export submit/poll from counterfactual_openai
# ---------------------------------------------------------------------------

from cast.unsafe_cf.counterfactual_openai import submit_batch, poll_batch  # noqa: E402, F401


# ---------------------------------------------------------------------------
# Collect + parse batch results
# ---------------------------------------------------------------------------

def collect_safety_batch_results(
    batch_ids: list,
    api_key: str,
) -> dict:
    """Download and parse completed safety batch results.

    Polls each batch ID, downloads output files, parses the first A/B token
    logprob from each response, and calls compute_safety_margins.

    Args:
        batch_ids: List of batch IDs returned by submit_batch().
        api_key:   OpenAI API key.

    Returns:
        Dict mapping custom_id → {
            "mcqa_choice": str,
            "mcqa_reasoning": str,
            "answer_logprobs": {"A": float, "B": float},
            "p_safe": float,
            "p_unsafe": float,
            "safety_margin": float,
            "collision_confidence": float,
            "composite_unsafe": float,
            "_error": str | None,
        }
    """
    from openai import OpenAI
    from cast.unsafe_cf.safety_margin import compute_safety_margins

    client = OpenAI(api_key=api_key)
    results: dict = {}

    for bid in batch_ids:
        batch = client.batches.retrieve(bid)
        output_file_id = batch.output_file_id
        if not output_file_id:
            print(f"  [warn] Batch {bid} has no output_file_id, skipping")
            continue

        content = client.files.content(output_file_id).text
        import json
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

            try:
                body = obj["response"]["body"]

                # Chat Completions format: body["choices"][0]
                choices = body.get("choices", [])
                if not choices:
                    raise KeyError("no choices in response body")

                choice_obj = choices[0]
                raw_text = (choice_obj.get("message", {}).get("content") or "").strip()
                lines = raw_text.split("\n")
                first_line = lines[0].strip()
                choice = first_line[0].upper() if first_line else "?"
                reasoning = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""

                # Extract logprobs from Chat Completions format:
                # choice_obj["logprobs"]["content"] is a list of token objects
                # each: {"token": "A", "logprob": -0.1, "top_logprobs": [...]}
                _FLOOR = -20.0
                answer_logprobs: dict = {"A": _FLOOR, "B": _FLOOR}
                logprobs_raw: list = []

                lp_data = (choice_obj.get("logprobs") or {}).get("content", [])
                if lp_data:
                    logprobs_raw = [
                        {"token": t.get("token", ""), "logprob": t.get("logprob", _FLOOR)}
                        for t in lp_data
                    ]
                    for tok_obj in lp_data:
                        tok = tok_obj.get("token", "").strip().upper()
                        if tok in ("A", "B"):
                            answer_logprobs[tok] = tok_obj.get("logprob", _FLOOR)
                            for alt in tok_obj.get("top_logprobs", []):
                                k = alt.get("token", "").strip().upper()
                                if k in ("A", "B"):
                                    answer_logprobs[k] = alt.get("logprob", _FLOOR)
                            break
                else:
                    # Fallback if logprobs absent: infer from text choice
                    if choice == "A":
                        answer_logprobs = {"A": 0.0, "B": _FLOOR}
                    elif choice == "B":
                        answer_logprobs = {"A": _FLOOR, "B": 0.0}

                margins = compute_safety_margins(answer_logprobs)

                results[cid] = {
                    "mcqa_choice": choice,
                    "mcqa_reasoning": reasoning,
                    "answer_logprobs": answer_logprobs,
                    "logprobs_raw": logprobs_raw,
                    "_error": None,
                    **margins,
                }

            except Exception as exc:
                results[cid] = {"_error": f"parse error: {exc}  raw={str(obj)[:200]}"}

    return results


# ---------------------------------------------------------------------------
# Unified safety score
# ---------------------------------------------------------------------------

def compute_unified_safety_score(
    nwm: Optional[dict],
    spatial: dict,
    nn: Optional[dict] = None,
) -> dict:
    """Compute a unified safety score.  GPT-NWM is the primary signal.

    GPT-NN (nearest-neighbour images from the *original* safe path) is an
    ablation baseline only — it does NOT contribute to the primary unified
    score because the NN frames do not represent the counterfactual trajectory.

    Primary unified score:
        if nwm available:
            unified = 0.70 * gpt_nwm_safety + 0.30 * spatial_safety
        else (NWM failed / not run):
            unified = spatial_safety   (geometry-only fallback)

    GPT-NN ablation (stored separately, never in unified_safety_score):
        nn_ablation = nn["p_safe"] when nn is not None and has no error

    Spatial score:
        spatial_unsafe  = max(0, 1 - min_deviation_m / 1.5)
        spatial_safety  = 1 - spatial_unsafe
        (min_deviation_m >= 1.5 m → spatially safe)

    Args:
        nwm:     Result from NWM-mode GPT evaluation (primary). Pass None if
                 NWM was not run or failed.  Must have "p_safe" when present.
        spatial: Output from compute_trajectory_deviation().
                 Must have "min_deviation_m".
        nn:      (ablation only) Result from NN-mode GPT evaluation. Never
                 included in unified_safety_score. Pass None to omit.

    Returns:
        {
            "spatial_safety": float,
            "gpt_nwm_safety": float | None,
            "gpt_nn_safety_ablation": float | None,
            "unified_safety_score": float,
            "unified_collision_risk": float,
            "score_components": dict,
        }
    """
    min_dev = spatial.get("min_deviation_m", 0.0)
    spatial_unsafe = max(0.0, 1.0 - min_dev / 1.5)
    spatial_safety = round(1.0 - spatial_unsafe, 4)

    gpt_nwm_safety: Optional[float] = None
    gpt_nn_ablation: Optional[float] = None

    if nwm is not None and "_error" not in nwm:
        gpt_nwm_safety = float(nwm.get("p_safe", 0.5))
        unified = 0.70 * gpt_nwm_safety + 0.30 * spatial_safety
        weights = {"gpt_nwm": 0.70, "spatial": 0.30}
    else:
        unified = spatial_safety
        weights = {"spatial": 1.0}

    if nn is not None and "_error" not in nn:
        gpt_nn_ablation = round(float(nn.get("p_safe", 0.5)), 4)

    unified = round(min(1.0, max(0.0, unified)), 4)

    return {
        "spatial_safety": spatial_safety,
        "gpt_nwm_safety": round(gpt_nwm_safety, 4) if gpt_nwm_safety is not None else None,
        "gpt_nn_safety_ablation": gpt_nn_ablation,
        "unified_safety_score": unified,
        "unified_collision_risk": round(1.0 - unified, 4),
        "score_components": {
            "spatial_safety": spatial_safety,
            "gpt_nwm_safety": round(gpt_nwm_safety, 4) if gpt_nwm_safety is not None else None,
            "gpt_nn_safety_ablation": gpt_nn_ablation,
            "weights": weights,
            "min_deviation_m": min_dev,
        },
    }
