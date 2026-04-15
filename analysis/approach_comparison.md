# Approach Comparison: Safe CF vs Unsafe CF Generation

## Counterfactual Generation Strategy

| Dimension | Original CAST (per-segment) | `unsafe_cf` (full trajectory) |
|---|---|---|
| Images sent per VLM call | 1 frame (segment keyframe) | N keyframes (one per segment) |
| Divergence choice | None — all segments queried independently | GPT-4o picks the critical moment |
| CF quality | Arbitrary — no scene context | Grounded in visible hazards / semantic conflicts |
| Failure type label | None | `physical` or `semantic` |
| VLM calls per trajectory | 1 per segment (e.g. 5–10 calls) | 1 per chunk |
| `scene_analysis` output | None | Full 3-phase analysis (objects, alignment, kinematic) |
| Thesis fit | Posterior collapse fix (CAST's goal) | Safety-critical moment identification (thesis) |
| Output volume | Many CFs (one per segment) | One CF per chunk (1–2 alternatives) |
| Token cost | Low per call, higher total | Higher per call, lower total |

## VLA Training Recipe

```
cast_filtered TFDS          ← safe trajectories with rich NL instructions
+ atomic_datasets/          ← atomic policy training + VLA breadth
+ cast_counterfactual TFDS  ← safe per-segment CFs (posterior collapse fix)
+ cast_unsafe_cf TFDS       ← NEW: unsafe CFs at safety-critical moments (thesis)
```

- **`cast_filtered`** and **`cast_counterfactual`**: run the original CAST pipeline
  (`generate_cast_dataset.py --hindsight-step --filter-step --cf-step --action-gen-step`)
- **`cast_unsafe_cf`**: run the unsafe pipeline
  (`unsafe_cf/generate_unsafe_cf.py` → `unsafe_cf/generate_unsafe_actions.py` → `tfds build`)

## Failure Type Taxonomy

| Type | Definition | Example |
|---|---|---|
| `physical` | Action steers robot into a collidable object visible in scene | Wall to the left → `adjust left` drives into it |
| `semantic` | Action contradicts instruction's implied direction or landmark | Instruction: "turn toward door" (visible right) → propose `turn left` |

## Bootstrap Path: Reconstructing Trajectories from Atomic TFRecords

The `atomic_datasets/` TFRecords already contain embedded images and position/yaw data.
Rather than downloading raw GoStanford2 or RECON data, run:

```bash
python analysis/reconstruct_episodes.py \
    --atomic-dir /home/vasu/thesis_work/atomic_datasets \
    --output-dir /path/to/reconstructed_trajectories
```

This produces GNM-format trajectory directories (`traj_data.pkl` + numbered JPEGs) that
can be fed directly into `generate_cast_dataset.py --hindsight-step`.

**Key fact**: `episode_id` in the TFRecord is a per-shard counter — NOT a shared key across
action classes. The grouping key is the base trajectory name in `file_path`
(strip `_chunk_N` suffix); temporal order = `chunk_N`.

## Source Files

| File | Role |
|---|---|
| `cast/data/utils/counterfactual.py` | Original CAST CF pipeline (Gemini/Vertex) |
| `cast/unsafe_cf/counterfactual_unsafe.py` | Unsafe CF orchestration (GPT-4o, full chunk) |
| `cast/unsafe_cf/counterfactual_openai.py` | OpenAI Responses API backend |
| `cast/unsafe_cf/prompts/cf_unsafe_prompt.txt` | Three-phase unsafe prompt |
| `cast/unsafe_cf/schemas/cf_unsafe_schema.json` | Output schema (divergence_segment_index, failure_type) |
| `analysis/reconstruct_episodes.py` | Atomic TFRecords → GNM-format trajectories |
| `analysis/serialize_outputs.py` | PKL → JSONL serialization |
| `analysis/compute_metrics.py` | CF output statistics |
| `analysis/visualize_cf.py` | Matplotlib figures |
