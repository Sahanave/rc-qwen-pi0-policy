"""BF16 FLUX 3 Action actor for the fine-tuned UR12e export."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from ..interfaces import ModelLoadConfig, SystemOne, decode_jpeg_pil, register_actor


@register_actor("flux_action")
class FluxActionActor(SystemOne):
    def _load(self, model: ModelLoadConfig) -> None:
        self._validate_checkpoint_path(model.model_path)
        path = Path(model.model_path)
        config = json.loads((path / "config.json").read_text())
        if (path / "config.native.json").exists() or config.get("quantization") is not None:
            raise ValueError("The FLUX actor requires an unquantized BF16 export")
        if (config["torch_dtype"], config["action_dim"], config["chunk_size"], config["fps"],
            config["action_parameterization"], config["gripper_flip_dims"]) != ("bfloat16", 7, 16, 20, "absolute", []):
            raise ValueError("Expected the 20 Hz BF16 UR12e export with 16 absolute 7-D targets")
        self._validate_camera_keys(dict.fromkeys(config["camera_keys"]))
        if self.config.resolved_action_format != "absolute" or self.config.num_denoising_steps < 1:
            raise ValueError("FLUX requires absolute actions and at least one denoising step")
        for key in ("state_normalization", "action_normalization"):
            stats = config.get(key) or {}
            low, high = stats.get("q01", ()), stats.get("q99", ())
            if (len(low) != 7 or len(high) != 7 or
                    not all(math.isfinite(lo) and math.isfinite(hi) and lo <= hi for lo, hi in zip(low, high))):
                raise ValueError(f"FLUX requires seven finite q01/q99 pairs in {key}")

        vae_path, text_path = path / "video_vae.safetensors", path / "text_encoder"
        if not vae_path.is_file() or not text_path.is_dir():
            raise FileNotFoundError(f"FLUX requires local video_vae.safetensors and text_encoder/ in {path}")
        os.environ.setdefault("F3_NATTEN_BACKEND", "flex-fna")

        from flux_action.models.text_encoder import load_text_encoder
        from flux_action.models.video_vae import load_video_vae
        from flux_action.policy import FluxActionPolicy

        self.device = model.device
        self.policy = FluxActionPolicy.from_pretrained(
            path, device=model.device, video_vae=load_video_vae(str(vae_path)),
            text_encoder=load_text_encoder(str(text_path)),
        )
        self.policy.config.num_inference_steps = self.config.num_denoising_steps
        if not self.policy.prepare_inference(compile=False):
            raise RuntimeError("FLUX requires the prepared CUDA BF16 inference backend")

    def reset(self) -> None:
        super().reset()
        self.policy.reset()

    def _predict_rows(self, obs: dict[str, Any], instruction: str) -> list[list[float]]:
        import numpy as np
        import torch

        proprio = obs["proprio"]
        batch = {
            feature: torch.from_numpy(np.array(decode_jpeg_pil(obs["images"][view])))
            .permute(2, 0, 1)[None].to(self.device)
            for view, feature in self.config.camera_keys.items()
        }
        batch.update(state=torch.tensor([[*proprio["joint_pos"], proprio["gripper"]]],
                                        dtype=torch.float32, device=self.device), task=[instruction])
        with torch.inference_mode():
            targets = self.policy.predict_action_chunk(batch)
            if targets.shape != (1, 16, 7) or not torch.isfinite(targets).all():
                raise ValueError("FLUX must predict a finite 16x7 absolute action chunk")
            return targets[0, :self.config.chunk_size].float().tolist()
