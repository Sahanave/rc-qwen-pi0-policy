"""LeRobot pi0 actor with configurable chunking and UR12e HOME_Q delta tracking."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..interfaces import (
    ActorResult,
    BaseActor,
    decode_jpeg_pil,
    register_actor,
    resolve_device,
    resolve_torch_dtype,
)
from ..validation import validate_actor_inputs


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


@register_actor("lerobot_pi0")
class Pi0Actor(BaseActor):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.policy: Any = None
        self.preprocess: Any = None
        self.postprocess: Any = None
        self.device: str = "cpu"

    def load(self) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy

        self.device = resolve_device(self.config.device)
        source = self.config.model_path
        cfg = PreTrainedConfig.from_pretrained(source)
        cfg.device = self.device
        if hasattr(cfg, "num_steps"):
            cfg.num_steps = self.config.num_denoising_steps
        if hasattr(cfg, "n_action_steps"):
            cfg.n_action_steps = min(int(getattr(cfg, "n_action_steps", 50)), self.config.chunk_size)

        self.policy = PI0Policy.from_pretrained(source, config=cfg)
        self.policy = self.policy.to(device=self.device)
        self.policy.eval()

        overrides: dict[str, Any] = {"device_processor": {"device": self.device}}
        from pathlib import Path

        source_path = Path(source)
        for cand in (
            source_path / "paligemma_tokenizer",
            source_path.parent / "paligemma_tokenizer",
        ):
            if cand.is_dir():
                overrides["tokenizer_processor"] = {"tokenizer_name": str(cand)}
                break

        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=source,
            preprocessor_overrides=overrides,
        )
        self.reset()

    def reset(self) -> None:
        super().reset()
        if self.policy is not None:
            self.policy.reset()

    def _to_schema_actions(self, rows: list[list[float]]) -> ActorResult:
        actions: list[dict[str, Any]] = []
        total_clamped = 0
        for row in rows:
            joints = row[:6]
            gripper = row[6] if len(row) >= 7 else 0.0
            if self.config.action_mode == "abs_to_delta":
                act, clamped = self.tracker.abs_target_to_delta(joints, gripper)
            else:
                act, clamped = self.tracker.apply_delta(joints, gripper)
            actions.append(act)
            total_clamped += clamped
        return ActorResult(actions=actions, raw_actions=rows, clamped_joints=total_clamped)

    def _resolve_camera_keys(self) -> dict[str, str]:
        """Map Reality Check views (wrist/left/right) onto the loaded policy's expected image keys."""
        configured = dict(self.config.camera_keys)
        expected = list((getattr(self.policy.config, "image_features", None) or {}).keys())
        if not expected or any(k in expected for k in configured.values()):
            return configured
        # Fallback for base checkpoints (e.g. lerobot/pi0_base using base_0_rgb / *_wrist_0_rgb).
        view_order = ["left", "wrist", "right"]
        return {view: feat for view, feat in zip(view_order, expected)}

    def predict_chunk(self, obs: dict[str, Any], sub_instruction: str) -> ActorResult:
        import torch

        if self.policy is None:
            raise RuntimeError("Pi0Actor.load() must be called before predict_chunk()")

        proprio = obs["proprio"]
        state_vec = list(proprio["joint_pos"]) + [float(proprio["gripper"])]
        frame: dict[str, Any] = {
            "observation.state": torch.tensor(state_vec, dtype=torch.float32),
            "task": sub_instruction,
        }
        camera_keys = self._resolve_camera_keys()
        frame.update(_pil_to_chw_tensor(obs, camera_keys))
        batch = self.preprocess(frame)
        state_proj = getattr(getattr(self.policy, "model", None), "state_proj", None)
        expected_state_dtype = getattr(getattr(state_proj, "weight", None), "dtype", None)
        self.last_input_spec = validate_actor_inputs(
            frame,
            expected_image_keys=list(camera_keys.values()),
            expected_state_dim=len(state_vec),
            preprocessed_batch=batch,
            expected_state_dtype=expected_state_dtype,
        )

        with torch.inference_mode():
            if hasattr(self.policy, "predict_action_chunk"):
                raw = self.policy.predict_action_chunk(batch)
                raw = self.postprocess(raw)
                rows = _normalize_action_rows(raw, self.config.chunk_size)
            else:
                rows = []
                for _ in range(self.config.chunk_size):
                    step_act = self.policy.select_action(batch)
                    step_act = self.postprocess(step_act)
                    rows.extend(_normalize_action_rows(step_act, 1))
        return self._to_schema_actions(rows)
