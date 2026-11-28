"""LeRobot pi0 actor with configurable chunking and UR12e HOME_Q delta tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..interfaces import ModelLoadConfig, register_actor
from ..validation import validate_actor_inputs
from .lerobot import LeRobotActor, _normalize_action_rows, _pil_to_chw_tensor


@register_actor("lerobot_pi0")
class Pi0Actor(LeRobotActor):
    def _load(self, model: ModelLoadConfig) -> None:
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy

        cfg = self._checkpoint_config(model)
        if hasattr(cfg, "num_steps"):
            cfg.num_steps = self.config.num_denoising_steps
        if hasattr(cfg, "n_action_steps"):
            cfg.n_action_steps = min(int(getattr(cfg, "n_action_steps", 50)), self.config.chunk_size)

        overrides: dict[str, Any] = {"device_processor": {"device": self.device}}
        source_path = Path(model.model_path)
        for cand in (
            source_path / "paligemma_tokenizer",
            source_path.parent / "paligemma_tokenizer",
        ):
            if cand.is_dir():
                overrides["tokenizer_processor"] = {"tokenizer_name": str(cand)}
                break

        self._load_policy(PI0Policy, model, cfg, overrides)

    def _predict_rows(self, obs: dict[str, Any], instruction: str) -> list[list[float]]:
        import torch

        state_vec = self._state_vector(obs)
        frame: dict[str, Any] = {
            "observation.state": torch.tensor(state_vec, dtype=torch.float32),
            "task": instruction,
        }
        camera_keys = self.config.camera_keys or {}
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
        return rows
