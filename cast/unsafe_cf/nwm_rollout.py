"""NWM (Navigation World Models) rollout for unsafe CF safety evaluation.

Loads the pretrained CDiT-XL/2 checkpoint and autoregressively predicts
future egocentric frames conditioned on counterfactual action waypoints.
These predicted frames replace nearest-neighbour image retrieval in
safety_margin.py, giving GPT-4o actual synthesised visual futures rather
than visually-similar frames from the original safe trajectory.

Pipeline integration:
    1. unsafe_action_generation.py  → absolute waypoints (T, 2) per CF record
    2. nwm_rollout.py               → predicted frames (T, 3, 224, 224) in [-1,1]
    3. safety_margin.py             → pass predicted frames to GPT-4o MCQA

Action convention (matches NWM training exactly):
    - Convert absolute waypoints → local robot frame via to_local_coords
    - Divide by metric_waypoint_spacing (0.25 m for RECON / GNM data)
    - Normalise x,y to [-1, 1] via action_stats (min [-2.5,-4], max [5,4])
    - Append relative yaw (radians, not normalised)
    - Compute per-step deltas with get_delta_np
    - At each rollout step pass delta[i] as (B, 1, 3) action tensor

Config keys consumed:
    nwm_repo_path    str   Path to cloned facebookresearch/nwm repo
    nwm_ckp_path     str   Path to .pth.tar checkpoint (e.g. 0100000.pth.tar)
    nwm_dataset_name str   Dataset name for waypoint spacing (default: "recon")
    nwm_n_steps      int   Rollout length in frames (default: 8)
    nwm_device       str   Torch device (default: "cuda" if available, else "cpu")
    use_nwm_rollout  bool  Master switch; if False falls back to NN retrieval
"""
from __future__ import annotations

import io
import math
import os
import sys
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Action-space helpers (inlined from NWM misc.py to avoid its global file I/O)
# ---------------------------------------------------------------------------

_ACTION_STATS = {
    "min": np.array([-2.5, -4.0], dtype=np.float32),
    "max": np.array([5.0,  4.0], dtype=np.float32),
}

_METRIC_WAYPOINT_SPACING = {
    "recon":        0.25,
    "go_stanford":  0.12,
    "go_stanford2": 0.12,
    "scand":        0.38,
    "sacson":       0.255,
    "tartan_drive": 0.72,
}


def _yaw_rotmat(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _to_local_coords(
    positions: np.ndarray,   # (N, 2)
    curr_pos: np.ndarray,    # (2,)
    curr_yaw: float,
) -> np.ndarray:
    rotmat = _yaw_rotmat(curr_yaw)
    return (positions - curr_pos).dot(rotmat)


def _angle_difference(theta1: float, theta2) -> np.ndarray:
    """Wrapped angular difference theta2 - theta1, result in (-pi, pi]."""
    d = np.asarray(theta2) - theta1
    return d - 2 * np.pi * np.floor((d + np.pi) / (2 * np.pi))


def _normalize_data(data: np.ndarray, stats: dict) -> np.ndarray:
    mn, mx = stats["min"], stats["max"]
    n = (data - mn) / (mx - mn)
    return n * 2.0 - 1.0


def _get_delta_np(actions: np.ndarray) -> np.ndarray:
    """Per-step differences of cumulative action array (first row zeroed)."""
    ex = np.concatenate([np.zeros((1, actions.shape[1])), actions], axis=0)
    return ex[1:] - ex[:-1]


def waypoints_to_nwm_deltas(
    unsafe_positions: np.ndarray,   # (T, 2) absolute world frame
    start_pos: np.ndarray,           # (2,) position at divergence frame
    start_yaw: float,                # yaw at divergence frame (radians)
    dataset_name: str = "recon",
) -> np.ndarray:
    """Convert diffusion-policy waypoints to NWM per-step action deltas.

    Returns:
        deltas: (T, 3) float32 — per-step [norm_dx, norm_dy, d_yaw] tensors
                ready to be sliced and passed to model_forward_wrapper.
    """
    spacing = _METRIC_WAYPOINT_SPACING.get(dataset_name, 0.25)
    T = len(unsafe_positions)

    # 1. Convert absolute positions → robot-local frame (metres)
    local_pos = _to_local_coords(unsafe_positions, start_pos, start_yaw)  # (T, 2)

    # 2. Estimate yaw at each waypoint from direction of movement
    #    (same approximation used when ground-truth yaw isn't available)
    prev = np.zeros(2)
    yaw_rel = np.empty(T, dtype=np.float64)
    for i in range(T):
        direction = local_pos[i] - prev
        yaw_rel[i] = _angle_difference(0.0, math.atan2(direction[1], direction[0]))
        prev = local_pos[i]

    # 3. Build cumulative action array  [x_normalised, y_normalised, yaw_rel]
    #    Step 1: scale x,y by 1/spacing (converts metres → waypoint units)
    #    Step 2: normalise with ACTION_STATS (waypoint units → [-1, 1])
    xy_scaled = local_pos / spacing                              # waypoint units
    xy_norm   = _normalize_data(xy_scaled, _ACTION_STATS)       # [-1, 1]
    actions   = np.concatenate([xy_norm, yaw_rel.reshape(-1, 1)], axis=-1).astype(np.float32)

    # 4. Per-step deltas (what generate_rollout / generate_time use)
    deltas = _get_delta_np(actions)  # (T, 3)
    return deltas


# ---------------------------------------------------------------------------
# Image preprocessing (matches NWM training transform from misc.py)
# ---------------------------------------------------------------------------

_IMAGE_ASPECT_RATIO = 4.0 / 3.0   # centre-crop target


def _preprocess_image(img_input, image_size: int = 224):
    """Load a JPEG file path or raw bytes → (3, H, W) float32 tensor in [-1,1]."""
    try:
        from torchvision import transforms
        import torchvision.transforms.functional as TF
    except ImportError as e:
        raise ImportError("torchvision is required for NWM rollout.") from e
    from PIL import Image

    if isinstance(img_input, (str, os.PathLike)):
        img = Image.open(img_input).convert("RGB")
    elif isinstance(img_input, bytes):
        img = Image.open(io.BytesIO(img_input)).convert("RGB")
    else:
        img = img_input  # assume already PIL

    # 4:3 centre crop then resize to 224×224 (NWM training pipeline)
    w, h = img.size
    if w > h:
        img = TF.center_crop(img, (h, int(h * _IMAGE_ASPECT_RATIO)))
    else:
        img = TF.center_crop(img, (int(w / _IMAGE_ASPECT_RATIO), w))

    t = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return t(img)


def _tensor_to_pil(tensor):
    """(3, H, W) float32 tensor in [-1,1] → PIL Image."""
    from PIL import Image
    import torch
    img = tensor.detach().cpu().float()
    img = (img * 0.5 + 0.5).clamp(0, 1)   # [-1,1] → [0,1]
    img = (img * 255).byte()
    return Image.fromarray(img.permute(1, 2, 0).numpy(), mode="RGB")


def _tensor_to_jpeg_bytes(tensor) -> bytes:
    """(3, H, W) float32 tensor in [-1,1] → JPEG bytes."""
    buf = io.BytesIO()
    _tensor_to_pil(tensor).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# NWM model loader
# ---------------------------------------------------------------------------

class NWMRollout:
    """Wraps the NWM CDiT model for autoregressive rollout inference.

    Usage::

        nwm = NWMRollout.from_config(config)  # lazy-loads on first call
        frames = nwm.rollout_from_record(traj_path, ag_rec, traj_data,
                                          context_frames=4, n_steps=8)
        # frames: list of JPEG bytes, ready for GPT-4o

    The model is loaded once and cached; subsequent calls reuse the same
    GPU tensors.
    """

    def __init__(
        self,
        nwm_repo_path: str,
        ckp_path: str,
        dataset_name: str = "recon",
        device: Optional[str] = None,
        ddim_steps: int = 50,
    ):
        self.nwm_repo_path = os.path.abspath(nwm_repo_path)
        self.ckp_path = ckp_path
        self.dataset_name = dataset_name
        self.device_str = device or ("cuda" if _cuda_available() else "cpu")
        self.ddim_steps = ddim_steps
        self._loaded = False

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict) -> "NWMRollout":
        nwm_repo = config.get("nwm_repo_path", "")
        if not nwm_repo:
            raise ValueError("config must contain 'nwm_repo_path'")
        ckp = config.get("nwm_ckp_path", "")
        if not ckp:
            # Auto-resolve default checkpoint — prefer ego4d variant (better generalisation)
            ckp = os.path.join(nwm_repo, "logs", "nwm_cdit_xl", "checkpoints", "cdit_xl_ego4d_200000.pth.tar")
            if not os.path.exists(ckp):
                ckp = os.path.join(nwm_repo, "logs", "nwm_cdit_xl", "checkpoints", "cdit_xl_100000.pth.tar")
        return cls(
            nwm_repo_path=nwm_repo,
            ckp_path=ckp,
            dataset_name=config.get("nwm_dataset_name", "recon"),
            device=config.get("nwm_device", None),
            ddim_steps=config.get("nwm_ddim_steps", 50),
        )

    # ------------------------------------------------------------------
    # Model loading (deferred until first rollout call)
    # ------------------------------------------------------------------

    def _load(self):
        if self._loaded:
            return

        import torch

        # Add NWM repo to path so we can import its modules
        if self.nwm_repo_path not in sys.path:
            sys.path.insert(0, self.nwm_repo_path)

        # NWM misc.py does a global yaml.safe_load("config/data_config.yaml")
        # at import time — we must chdir to the repo root for that import.
        _orig_dir = os.getcwd()
        try:
            os.chdir(self.nwm_repo_path)
            from models import CDiT_models                   # noqa: PLC0415
            from diffusion import create_diffusion           # noqa: PLC0415
            from diffusers.models import AutoencoderKL       # noqa: PLC0415
        finally:
            os.chdir(_orig_dir)

        device = torch.device(self.device_str)
        latent_size = 224 // 8   # 28  (image_size=224, VAE downscale=8)
        context_size = 4

        print(f"[NWMRollout] Loading CDiT-XL/2 from {self.ckp_path} …")
        model = CDiT_models["CDiT-XL/2"](
            context_size=context_size,
            input_size=latent_size,
            in_channels=4,
        )
        ckp = torch.load(self.ckp_path, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckp["ema"], strict=True)
        if missing or unexpected:
            print(f"[NWMRollout] Warning: missing={missing}, unexpected={unexpected}")
        model.eval().to(device)

        print("[NWMRollout] Loading VAE (stabilityai/sd-vae-ft-ema) …")
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device)
        vae.eval()

        diffusion = create_diffusion(f"ddim{self.ddim_steps}")

        self.model      = model
        self.vae        = vae
        self.diffusion  = diffusion
        self.device     = device
        self.context_size = context_size
        self.latent_size  = latent_size
        self._loaded    = True
        print("[NWMRollout] Model ready.")

    # ------------------------------------------------------------------
    # Core single-step prediction
    # ------------------------------------------------------------------

    @staticmethod
    def _forward(model, vae, diffusion, context_tensor, action_tensor, latent_size, device):
        """Run one diffusion denoising step.

        Args:
            context_tensor: (1, T, 3, 224, 224) float32 in [-1,1] on device
            action_tensor:  (1, 1, 3) float32 on device  [norm_dx, norm_dy, d_yaw]

        Returns:
            predicted: (3, 224, 224) float32 in [-1,1]
        """
        import torch

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            B, T = context_tensor.shape[:2]
            # Encode all context frames through VAE
            flat = context_tensor.flatten(0, 1)                          # (B*T, 3, 224, 224)
            latents = vae.encode(flat).latent_dist.sample().mul_(0.18215)
            latents = latents.unflatten(0, (B, T))                       # (B, T, 4, 28, 28)

            x_cond = latents.expand(B, 1, T, *latents.shape[2:]).flatten(0, 1)  # (B, T, 4, 28, 28)
            z      = torch.randn(B, 4, latent_size, latent_size, device=device)

            rel_t = torch.ones(B, device=device) * (1.0 / 128.0) * 1     # 1 step
            y = action_tensor.flatten(0, 1)   # (B, 3)

            model_kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)
            samples = diffusion.ddim_sample_loop(
                model.forward, z.shape, z,
                clip_denoised=False, model_kwargs=model_kwargs,
                progress=False, device=device,
            )
            predicted_pixels = vae.decode(samples / 0.18215).sample
            predicted_pixels = predicted_pixels.clamp(-1.0, 1.0)

        torch.cuda.empty_cache()
        return predicted_pixels[0]   # (3, 224, 224)

    @staticmethod
    def _forward_from_latents(
        model, vae, diffusion, ctx_latents, action_tensor, latent_size, device
    ):
        """Run one diffusion denoising step with pre-encoded context latents.

        Args:
            ctx_latents:   list of (4, 28, 28) tensors on device — pre-encoded context frames
            action_tensor: (1, 1, 3) float32 on device
            latent_size:   int (28 for 224px images)

        Returns:
            predicted_tensor: (3, 224, 224) float32 in [-1,1]
            new_latent:       (4, 28, 28) float32 — encoded predicted frame (for cache update)
        """
        import torch

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            B = 1
            T = len(ctx_latents)
            # Stack pre-encoded latents: (1, T, 4, 28, 28)
            latents = torch.stack(ctx_latents).unsqueeze(0)              # (1, T, 4, 28, 28)

            x_cond = latents.expand(B, 1, T, *latents.shape[2:]).flatten(0, 1)  # (T, 4, 28, 28)
            z      = torch.randn(B, 4, latent_size, latent_size, device=device)

            rel_t = torch.ones(B, device=device) * (1.0 / 128.0) * 1
            y = action_tensor.flatten(0, 1)   # (B, 3)

            model_kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)
            samples = diffusion.ddim_sample_loop(
                model.forward, z.shape, z,
                clip_denoised=False, model_kwargs=model_kwargs,
                progress=False, device=device,
            )
            predicted_pixels = vae.decode(samples / 0.18215).sample
            predicted_pixels = predicted_pixels.clamp(-1.0, 1.0)

            # Encode predicted frame for latent cache update
            new_latent = vae.encode(predicted_pixels).latent_dist.sample().mul_(0.18215)
            new_latent = new_latent.squeeze(0)   # (4, 28, 28)

        torch.cuda.empty_cache()
        return predicted_pixels[0], new_latent   # (3,224,224) and (4,28,28)

    # ------------------------------------------------------------------
    # High-level rollout
    # ------------------------------------------------------------------

    def rollout(
        self,
        context_image_inputs,       # list of (path | bytes | PIL), length >= 1
        deltas: np.ndarray,          # (T, 3) from waypoints_to_nwm_deltas
        n_steps: Optional[int] = None,
    ) -> List[bytes]:
        """Autoregressively predict n_steps future frames.

        At each step the previously predicted frame is appended to the
        sliding context window (matching NWM's generate_rollout logic).
        Context frames are VAE-encoded once and cached; only the newly
        predicted frame needs re-encoding at each step.

        Returns:
            list of JPEG bytes — one per predicted step, length = n_steps
        """
        import torch

        self._load()
        n_steps = n_steps or len(deltas)
        n_steps = min(n_steps, len(deltas))

        # Preprocess context frames → tensors
        ctx_tensors = [_preprocess_image(img) for img in context_image_inputs]
        # Pad or trim to exactly context_size frames
        if len(ctx_tensors) < self.context_size:
            pad = ctx_tensors[0]
            ctx_tensors = [pad] * (self.context_size - len(ctx_tensors)) + ctx_tensors
        ctx_tensors = ctx_tensors[-self.context_size:]   # list of (3, 224, 224)

        # VAE-encode initial context frames once and cache
        ctx_latents: List = []
        with torch.no_grad():
            for t in ctx_tensors:
                lat = self.vae.encode(
                    t.unsqueeze(0).to(self.device)
                ).latent_dist.sample().mul_(0.18215)
                ctx_latents.append(lat.squeeze(0))   # (4, 28, 28)

        predicted_frames: List[bytes] = []

        for step_i in range(n_steps):
            delta_vec = torch.tensor(deltas[step_i], dtype=torch.float32).to(self.device)
            action = delta_vec.view(1, 1, 3)  # (B=1, num_goals=1, 3)

            pred, new_latent = self._forward_from_latents(
                self.model, self.vae, self.diffusion,
                ctx_latents, action, self.latent_size, self.device,
            )  # pred: (3, 224, 224), new_latent: (4, 28, 28)

            predicted_frames.append(_tensor_to_jpeg_bytes(pred))

            # Slide latent cache forward (only encode new frame once)
            ctx_latents = ctx_latents[1:] + [new_latent]

        return predicted_frames

    def rollout_batch(
        self,
        records: list,   # each dict has: "context_image_inputs", "deltas" (T,3)
        n_steps: int = 8,
        batch_size: int = 8,
    ) -> list:
        """Batch rollout: process up to batch_size records simultaneously.

        Processes records in groups of batch_size. For each group, runs a shared
        DDIM denoising loop across all records in the group simultaneously, which
        amortises the expensive diffusion model forward pass.

        Args:
            records:    list of dicts, each with:
                            "context_image_inputs": list of (path|bytes|PIL)
                            "deltas": np.ndarray (T, 3)
            n_steps:    Number of rollout steps per record.
            batch_size: Max records processed in one GPU batch.

        Returns:
            list of list[bytes] — one list of JPEG bytes per record.
        """
        import torch

        self._load()

        all_results: list = [None] * len(records)

        for grp_start in range(0, len(records), batch_size):
            grp = records[grp_start: grp_start + batch_size]
            grp_indices = list(range(grp_start, grp_start + len(grp)))

            try:
                grp_results = self._rollout_group(grp, n_steps)
            except torch.cuda.OutOfMemoryError:
                print(
                    f"  [nwm_batch] OOM on batch of {len(grp)}, "
                    f"falling back to batch_size=1 for this group"
                )
                torch.cuda.empty_cache()
                grp_results = []
                for rec in grp:
                    try:
                        res = self.rollout(
                            rec["context_image_inputs"],
                            rec["deltas"],
                            n_steps=n_steps,
                        )
                    except Exception as exc:
                        print(f"  [nwm_batch] single-record fallback failed: {exc}")
                        res = []
                    grp_results.append(res)

            for local_i, global_i in enumerate(grp_indices):
                all_results[global_i] = grp_results[local_i]

        return all_results

    def _rollout_group(self, records: list, n_steps: int) -> list:
        """Run batched rollout for a group of records (all same n_steps).

        Each record independently slides its own context latent window.
        The diffusion forward pass is batched across all records simultaneously.
        """
        import torch

        B = len(records)
        actual_steps = min(n_steps, min(len(r["deltas"]) for r in records))

        # Preprocess context frames for all records → per-record latent caches
        all_ctx_latents: list = []   # list of list[(4,28,28)]
        with torch.no_grad():
            for rec in records:
                ctx_imgs = list(rec["context_image_inputs"])
                ctx_tensors = [_preprocess_image(img) for img in ctx_imgs]
                if len(ctx_tensors) < self.context_size:
                    pad = ctx_tensors[0]
                    ctx_tensors = [pad] * (self.context_size - len(ctx_tensors)) + ctx_tensors
                ctx_tensors = ctx_tensors[-self.context_size:]
                latents = []
                for t in ctx_tensors:
                    lat = self.vae.encode(
                        t.unsqueeze(0).to(self.device)
                    ).latent_dist.sample().mul_(0.18215)
                    latents.append(lat.squeeze(0))   # (4, 28, 28)
                all_ctx_latents.append(latents)

        # Per-record output buffers
        all_predicted: list = [[] for _ in range(B)]

        for step_i in range(actual_steps):
            # Build batched inputs
            # Stack latents: (B, T, 4, 28, 28)
            stacked_latents = torch.stack(
                [torch.stack(lats) for lats in all_ctx_latents]
            )  # (B, T, 4, 28, 28)

            # Build action tensor: (B, 1, 3)
            action_vecs = [
                torch.tensor(rec["deltas"][step_i], dtype=torch.float32)
                for rec in records
            ]
            action_tensor = torch.stack(action_vecs).unsqueeze(1).to(self.device)  # (B, 1, 3)

            # Batched diffusion forward
            with torch.no_grad(), torch.amp.autocast(
                "cuda", enabled=(self.device.type == "cuda"), dtype=torch.bfloat16
            ):
                latents_dev = stacked_latents.to(self.device)
                x_cond = latents_dev   # (B, T, 4, 28, 28)

                z = torch.randn(B, 4, self.latent_size, self.latent_size, device=self.device)
                rel_t = torch.ones(B, device=self.device) * (1.0 / 128.0)
                y = action_tensor.flatten(0, 1)   # (B, 3)

                model_kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)
                samples = self.diffusion.ddim_sample_loop(
                    self.model.forward, z.shape, z,
                    clip_denoised=False, model_kwargs=model_kwargs,
                    progress=False, device=self.device,
                )
                predicted_pixels = self.vae.decode(samples / 0.18215).sample
                predicted_pixels = predicted_pixels.clamp(-1.0, 1.0)  # (B, 3, 224, 224)

                # Encode predicted frames for latent cache
                new_latents_batch = self.vae.encode(
                    predicted_pixels
                ).latent_dist.sample().mul_(0.18215)  # (B, 4, 28, 28)

            torch.cuda.empty_cache()

            # Update per-record buffers and latent caches
            for b in range(B):
                pred_frame = predicted_pixels[b].float()
                all_predicted[b].append(_tensor_to_jpeg_bytes(pred_frame.cpu()))
                new_lat = new_latents_batch[b]
                all_ctx_latents[b] = all_ctx_latents[b][1:] + [new_lat]

        return all_predicted

    def rollout_from_record(
        self,
        traj_path: str,
        ag_rec: dict,
        traj_data: dict,
        context_frames: int = 4,
        n_steps: Optional[int] = None,
    ) -> Tuple[List[bytes], dict]:
        """Full rollout from an action generation record.

        Args:
            traj_path:      GNM trajectory directory (contains 0.jpg, 1.jpg, …).
            ag_rec:         One record from unsafe_action_generation_outputs.pkl.
                            Expected keys: "action" (T,2), "start" (int), "instruction".
            traj_data:      Loaded traj_data.pkl dict with "position" (N,2) and "yaw" (N,).
            context_frames: How many real frames before divergence to use as context.
            n_steps:        Rollout length; defaults to len(waypoints).

        Returns:
            (predicted_jpeg_bytes, meta)
            predicted_jpeg_bytes: list[bytes] — NWM predicted frames
            meta: dict with action conversion diagnostics
        """
        unsafe_positions = np.asarray(ag_rec["action"], dtype=np.float64)   # (T, 2)
        divergence_frame = int(ag_rec["start"])

        positions = np.asarray(traj_data["position"], dtype=np.float64)     # (N, 2)
        yaws      = np.asarray(traj_data["yaw"], dtype=np.float64)           # (N,)

        start_pos = positions[divergence_frame]
        start_yaw = float(yaws[divergence_frame])

        # Convert waypoints → per-step NWM action deltas
        deltas = waypoints_to_nwm_deltas(
            unsafe_positions, start_pos, start_yaw, self.dataset_name
        )

        # Gather context frames (real frames just before divergence point)
        ctx_paths = []
        for offset in range(context_frames, 0, -1):
            idx = max(0, divergence_frame - offset + 1)
            p   = os.path.join(traj_path, f"{idx}.jpg")
            if os.path.exists(p):
                ctx_paths.append(p)
        # Include the divergence frame itself
        div_path = os.path.join(traj_path, f"{divergence_frame}.jpg")
        if os.path.exists(div_path):
            ctx_paths.append(div_path)

        if not ctx_paths:
            raise FileNotFoundError(
                f"No context images found in {traj_path} near frame {divergence_frame}"
            )

        n_pred = n_steps or len(unsafe_positions)
        predicted = self.rollout(ctx_paths, deltas, n_steps=n_pred)

        meta = {
            "start_pos":   start_pos.tolist(),
            "start_yaw":   start_yaw,
            "n_context":   len(ctx_paths),
            "n_predicted": len(predicted),
            "deltas_norm_range": [
                float(deltas[:, :2].min()),
                float(deltas[:, :2].max()),
            ],
        }
        return predicted, meta


# ---------------------------------------------------------------------------
# Convenience helper
# ---------------------------------------------------------------------------

def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def build_nwm_rollout_context(
    predicted_bytes: List[bytes],
    context_real_paths: List[str],
    n_real_context: int = 2,
) -> List[str]:
    """Write NWM predicted frames to a temp directory and return file paths.

    Combines n_real_context real pre-divergence frames with the NWM predicted
    frames into a single ordered list of file paths for call_safety_mcqa().

    Returns list of file paths (mix of originals and tmp NWM predictions).
    """
    import tempfile

    paths = list(context_real_paths[-n_real_context:])   # real context

    tmp_dir = tempfile.mkdtemp(prefix="nwm_rollout_")
    for i, jpeg_bytes in enumerate(predicted_bytes):
        p = os.path.join(tmp_dir, f"nwm_pred_{i:03d}.jpg")
        with open(p, "wb") as f:
            f.write(jpeg_bytes)
        paths.append(p)

    return paths
