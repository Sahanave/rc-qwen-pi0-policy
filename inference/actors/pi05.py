"""Offline LeRobot π0.5 actor for native, absolute-action checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..interfaces import ModelLoadConfig, register_actor
from ..validation import validate_actor_inputs
from .lerobot import LeRobotActor, _normalize_action_rows, _pil_to_chw_tensor


def _select_medoid_chunk(candidates: list[list[list[float]]]) -> list[list[float]]:
    """Return the sampled action chunk with smallest total L2 distance to all candidates."""
    if len(candidates) <= 1:
        return candidates[0]
    arr = np.asarray(candidates, dtype=np.float64)
    diffs = arr[:, None, :, :] - arr[None, :, :, :]
    dists = np.linalg.norm(diffs.reshape(len(candidates), len(candidates), -1), axis=-1)
    best_idx = int(np.argmin(dists.sum(axis=1)))
    return candidates[best_idx]


@register_actor("lerobot_pi05")
class Pi05Actor(LeRobotActor):
    normalization_pairs = (("q01", "q99"),)

    def _load(self, model: ModelLoadConfig) -> None:
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from safetensors.torch import load_model

        cfg = self._checkpoint_config(model)
        if cfg.type != "pi05" or cfg.use_relative_actions or self.config.resolved_action_format != "absolute":
            raise ValueError("Pi05Actor requires a π0.5 checkpoint and absolute joint targets")
        cfg.num_inference_steps = self.config.num_denoising_steps

        source = Path(model.model_path)
        tokenizer = source / "tokenizer"
        if not tokenizer.is_dir():
            raise FileNotFoundError(f"Pi05Actor requires the checkpoint's local tokenizer: {tokenizer}")
        # LeRobot's PI05Policy.from_pretrained can return an uninitialized policy on load errors.
        self.policy = PI05Policy(cfg)
        load_model(self.policy, source / "model.safetensors", strict=True)
        self.policy.to(device=self.device).eval()
        self._load_processors(model, {
            "device_processor": {"device": self.device},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer)},
        })

    def validate(self) -> None:
        super().validate()
        if self._state_dim != 7:
            raise ValueError("Pi05Actor requires a seven-value state (six joints and gripper)")
        if self.policy.config.chunk_size < self.config.chunk_size:
            raise ValueError("Pi05Actor cannot request more actions than the checkpoint's chunk size")

    def _predict_rows(self, obs: dict[str, Any], instruction: str) -> list[list[float]]:
        import torch

        camera_keys = self.config.camera_keys or {}
        frame = {
            "observation.state": torch.tensor(self._state_vector(obs), dtype=torch.float32),
            "task": instruction,
            **_pil_to_chw_tensor(obs, camera_keys),
        }
        with torch.inference_mode():
            batch = self.preprocess(frame)
            self.last_input_spec = validate_actor_inputs(
                frame, expected_image_keys=list(camera_keys.values()), expected_state_dim=7,
                preprocessed_batch=batch,
            )
            actions = self.postprocess(self.policy.predict_action_chunk(dict(batch)))
            first = _normalize_action_rows(actions, self.config.chunk_size)
            if self.config.num_action_samples <= 1:
                return first
            candidates = [first]
            for _ in range(self.config.num_action_samples - 1):
                sampled = self.postprocess(self.policy.predict_action_chunk(dict(batch)))
                candidates.append(_normalize_action_rows(sampled, self.config.chunk_size))
        return _select_medoid_chunk(candidates)
