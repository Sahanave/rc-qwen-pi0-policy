"""Offline checkpoint loading and validation shared by LeRobot actors."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..interfaces import SystemOne, ModelLoadConfig, decode_jpeg_pil


def _pil_to_chw_tensor(obs: dict[str, Any], camera_keys: dict[str, str]) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    images = obs.get("images") or {}
    for view, feature_key in camera_keys.items():
        if view not in images:
            continue
        img = decode_jpeg_pil(images[view])
        arr = np.asarray(img, dtype=np.float32) / 255.0
        out[feature_key] = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    return out


def _normalize_action_rows(action: Any, max_rows: int) -> list[list[float]]:
    import torch

    if isinstance(action, dict):
        action = action["action"]
    if not isinstance(action, torch.Tensor):
        action = torch.as_tensor(action, dtype=torch.float32)
    t = action.detach().to(dtype=torch.float32, device="cpu")
    if t.ndim == 3:
        t = t[0]  # [B, T, D] -> [T, D]
    elif t.ndim == 1:
        t = t.unsqueeze(0)  # [D] -> [1, D]
    return t[:max_rows].tolist()


class LeRobotActor(SystemOne):
    normalization_pairs = (("mean", "std"), ("min", "max"), ("q01", "q99"), ("q10", "q90"))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.policy: Any = None
        self.preprocess: Any = None
        self.postprocess: Any = None
        self.device = "cpu"

    def _checkpoint_config(self, model: ModelLoadConfig) -> Any:
        self._validate_checkpoint_path(model.model_path)
        from lerobot.configs.policies import PreTrainedConfig

        self.device = model.device
        cfg = PreTrainedConfig.from_pretrained(model.model_path, local_files_only=True)
        cfg.device = self.device
        return cfg

    def _load_policy(
        self, policy_type: Any, model: ModelLoadConfig, cfg: Any, overrides: dict[str, Any], **to: Any
    ) -> None:
        self.policy = policy_type.from_pretrained(
            model.model_path, config=cfg, strict=True, local_files_only=True
        ).to(device=self.device, **to).eval()
        self._load_processors(model, overrides)

    def _load_processors(self, model: ModelLoadConfig, overrides: dict[str, Any]) -> None:
        from lerobot.policies.factory import make_pre_post_processors

        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config, pretrained_path=model.model_path, preprocessor_overrides=overrides,
        )

    def validate(self) -> None:
        cfg = self.policy.config
        self._validate_camera_keys(cfg.image_features)
        action = cfg.output_features.get("action")
        if action is None or tuple(action.shape) != (7,):
            raise ValueError("Actor checkpoint must declare an action dimension of 7")
        state = cfg.input_features.get("observation.state")
        if state is None or tuple(state.shape) not in ((6,), (7,)):
            raise ValueError("Actor checkpoint must declare an observation.state dimension of 6 or 7")
        self._state_dim = state.shape[0]
        self._validate_normalization(self.preprocess, "normalizer_processor", "observation.state", self._state_dim)
        self._validate_normalization(self.postprocess, "unnormalizer_processor", "action", 7)

    def _validate_normalization(self, pipeline: Any, registry_name: str, feature: str, size: int) -> None:
        for step in pipeline.steps:
            if getattr(step, "_registry_name", None) != registry_name:
                continue
            state = step.state_dict()
            for lower, upper in self.normalization_pairs:
                first, second = state.get(f"{feature}.{lower}"), state.get(f"{feature}.{upper}")
                if first is None or second is None:
                    continue
                lo, hi = (np.asarray(t.detach().float().cpu()) for t in (first, second))
                if (lo.shape == hi.shape == (size,) and np.isfinite(lo).all() and np.isfinite(hi).all()
                        and (hi >= (0 if upper == "std" else lo)).all()):
                    return
        raise ValueError(f"Actor checkpoint {registry_name} lacks valid {feature} normalization statistics")

    def _state_vector(self, obs: dict[str, Any]) -> list[float]:
        proprio = obs["proprio"]
        joints = list(proprio["joint_pos"])
        return joints + [float(proprio["gripper"])] if self._state_dim == 7 else joints

    def reset(self) -> None:
        super().reset()
        if self.policy is not None:
            self.policy.reset()
