"""Optional swap-in SmolVLA actor (Apache-2.0 fallback behind the same BaseActor interface)."""

from __future__ import annotations

from typing import Any

from ..interfaces import ActorResult, BaseActor, register_actor, resolve_device
from .pi0 import _normalize_action_rows, _pil_to_chw_tensor


@register_actor("lerobot_smolvla")
class SmolVLAActor(BaseActor):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.policy: Any = None
        self.preprocess: Any = None
        self.postprocess: Any = None
        self.device: str = "cpu"

    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.device = resolve_device(self.config.device)
        source = self.config.model_path
        cfg = PreTrainedConfig.from_pretrained(source)
        cfg.device = self.device
        self.policy = SmolVLAPolicy.from_pretrained(source, config=cfg)
        self.policy.eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=source,
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )
        self.reset()

    def reset(self) -> None:
        super().reset()
        if self.policy is not None:
            self.policy.reset()

    def predict_chunk(self, obs: dict[str, Any], sub_instruction: str) -> ActorResult:
        import torch

        if self.policy is None:
            raise RuntimeError("SmolVLAActor.load() must be called before predict_chunk()")

        frame: dict[str, Any] = {
            "observation.state": torch.tensor(obs["proprio"]["joint_pos"], dtype=torch.float32),
            "task": sub_instruction,
        }
        frame.update(_pil_to_chw_tensor(obs, self.config.camera_keys))
        batch = self.preprocess(frame)

        rows: list[list[float]] = []
        with torch.inference_mode():
            for _ in range(self.config.chunk_size):
                raw = self.policy.select_action(batch)
                raw = self.postprocess(raw)
                rows.extend(_normalize_action_rows(raw, 1))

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
