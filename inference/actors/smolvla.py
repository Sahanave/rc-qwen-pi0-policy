"""Optional swap-in SmolVLA actor (Apache-2.0 fallback behind the same SystemOne interface)."""

from __future__ import annotations

from typing import Any

from ..interfaces import ModelLoadConfig, register_actor, resolve_torch_dtype
from .lerobot import LeRobotActor, _normalize_action_rows, _pil_to_chw_tensor


@register_actor("lerobot_smolvla")
class SmolVLAActor(LeRobotActor):
    def _load(self, model: ModelLoadConfig) -> None:
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        cfg = self._checkpoint_config(model)
        dtype = resolve_torch_dtype(model.dtype) if self.device.startswith("cuda") else torch.float32
        self._load_policy(
            SmolVLAPolicy, model, cfg, {"device_processor": {"device": self.device}}, dtype=dtype,
        )

    def _predict_rows(self, obs: dict[str, Any], instruction: str) -> list[list[float]]:
        import torch

        frame: dict[str, Any] = {
            "observation.state": torch.tensor(self._state_vector(obs), dtype=torch.float32),
            "task": instruction,
        }
        frame.update(_pil_to_chw_tensor(obs, self.config.camera_keys or {}))
        batch = self.preprocess(frame)

        rows: list[list[float]] = []
        with torch.inference_mode():
            for _ in range(self.config.chunk_size):
                raw = self.policy.select_action(batch)
                raw = self.postprocess(raw)
                rows.extend(_normalize_action_rows(raw, 1))

        return rows
