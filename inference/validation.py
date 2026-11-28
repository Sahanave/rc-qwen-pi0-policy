"""Pre-inference input schema, shape, value-range, and dtype validation."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


class InputValidationError(ValueError):
    """Raised when an observation or model tensor batch violates expected schema/dtypes."""


def _tensor_summary(value: Any) -> dict[str, Any]:
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        summary: dict[str, Any] = {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
        if hasattr(value, "device"):
            summary["device"] = str(value.device)
        return summary
    if isinstance(value, str):
        return {"dtype": "str", "len": len(value)}
    if isinstance(value, (list, tuple)):
        return {"dtype": type(value).__name__, "len": len(value)}
    return {"dtype": type(value).__name__}


def summarize_batch(batch: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return a JSON-serializable map of key -> {dtype, shape, device} for telemetry."""
    return {k: _tensor_summary(v) for k, v in batch.items()}


def validate_observation(
    obs: Mapping[str, Any],
    *,
    required_views: Sequence[str] = ("wrist", "left", "right"),
    require_goal_views: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate an incoming Reality Check schema-v3 observation before planner/actor calls."""
    errors: list[str] = []

    if obs.get("schema_version") != 3:
        errors.append(f"schema_version={obs.get('schema_version')!r} (expected 3)")
    if not isinstance(obs.get("episode_id"), str) or not obs.get("episode_id"):
        errors.append(f"episode_id must be a non-empty str, got {obs.get('episode_id')!r}")
    step = obs.get("step")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        errors.append(f"step must be int >= 0, got {step!r}")
    if not isinstance(obs.get("instruction"), str) or not obs.get("instruction", "").strip():
        errors.append("instruction must be a non-empty str")

    images = obs.get("images")
    if not isinstance(images, Mapping):
        errors.append(f"images must be a dict, got {type(images).__name__}")
    else:
        for view in required_views:
            val = images.get(view)
            if not isinstance(val, str) or not val:
                errors.append(f"images[{view!r}] missing or not a base64 JPEG str")

    if require_goal_views:
        goal = obs.get("goal")
        if not isinstance(goal, Mapping):
            errors.append(f"goal must be a dict when goal views are required, got {type(goal).__name__}")
        else:
            for view in require_goal_views:
                val = goal.get(view)
                if not isinstance(val, str) or not val:
                    errors.append(f"goal[{view!r}] missing or not a base64 JPEG str")

    proprio = obs.get("proprio")
    if not isinstance(proprio, Mapping):
        errors.append(f"proprio must be a dict, got {type(proprio).__name__}")
    else:
        jpos = proprio.get("joint_pos")
        if not isinstance(jpos, (list, tuple)) or len(jpos) != 6:
            errors.append(f"proprio.joint_pos must have 6 floats, got {type(jpos).__name__} len={len(jpos) if isinstance(jpos, (list, tuple)) else 'n/a'}")
        elif not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in jpos):
            errors.append("proprio.joint_pos contains non-finite or non-numeric values")

        gripper = proprio.get("gripper")
        if not isinstance(gripper, (int, float)) or isinstance(gripper, bool) or not math.isfinite(float(gripper)):
            errors.append(f"proprio.gripper must be a finite float, got {gripper!r}")
        elif not (0.0 <= float(gripper) <= 1.0):
            errors.append(f"proprio.gripper={gripper} outside [0.0, 1.0]")

    if errors:
        raise InputValidationError("Invalid Reality Check observation:\n- " + "\n- ".join(errors))

    return {
        "schema_version": 3,
        "views": sorted(images.keys()) if isinstance(images, Mapping) else [],
        "goal_views": sorted((obs.get("goal") or {}).keys()) if isinstance(obs.get("goal"), Mapping) else [],
        "joint_pos_len": 6,
        "gripper": float(proprio["gripper"]),
    }


def validate_planner_inputs(
    model_inputs: Mapping[str, Any],
    *,
    expected_device: str,
    num_images: int,
) -> dict[str, dict[str, Any]]:
    """Validate tokenized/vision tensors passed into QwenVLPlanner.model.generate()."""
    import torch

    errors: list[str] = []
    for key in ("input_ids", "attention_mask"):
        t = model_inputs.get(key)
        if not isinstance(t, torch.Tensor):
            errors.append(f"planner input {key!r} missing or not a torch.Tensor")
            continue
        if t.dtype != torch.int64:
            errors.append(f"planner input {key!r} dtype={t.dtype} (expected torch.int64)")
        if t.ndim != 2:
            errors.append(f"planner input {key!r} ndim={t.ndim} (expected 2 [B, L])")
        if t.device.type != expected_device.split(":")[0]:
            errors.append(f"planner input {key!r} on {t.device} (expected {expected_device})")

    if num_images > 0:
        pv = model_inputs.get("pixel_values")
        if not isinstance(pv, torch.Tensor):
            errors.append("planner input 'pixel_values' missing despite non-empty images")
        else:
            if not pv.is_floating_point():
                errors.append(f"planner input 'pixel_values' dtype={pv.dtype} (expected float/bf16/fp16)")
            if not torch.isfinite(pv).all():
                errors.append("planner input 'pixel_values' contains NaN/Inf")
            if pv.device.type != expected_device.split(":")[0]:
                errors.append(f"planner input 'pixel_values' on {pv.device} (expected {expected_device})")

        grid = model_inputs.get("image_grid_thw")
        if grid is not None:
            if not isinstance(grid, torch.Tensor) or grid.dtype != torch.int64:
                errors.append(f"planner input 'image_grid_thw' must be torch.int64, got {getattr(grid, 'dtype', type(grid).__name__)}")
            elif grid.ndim != 2 or grid.shape != (num_images, 3):
                errors.append(f"planner input 'image_grid_thw' shape={tuple(grid.shape)} (expected ({num_images}, 3))")

    if errors:
        raise InputValidationError("Invalid QwenVLPlanner inputs:\n- " + "\n- ".join(errors))

    return summarize_batch(model_inputs)


def validate_actor_inputs(
    frame: Mapping[str, Any],
    *,
    expected_image_keys: Sequence[str],
    expected_state_dim: int = 7,
    preprocessed_batch: Mapping[str, Any] | None = None,
    expected_state_dtype: Any = None,
) -> dict[str, dict[str, Any]]:
    """Validate raw actor frame and (optionally) preprocessed LeRobot pi0/SmolVLA batch."""
    import torch

    errors: list[str] = []

    task = frame.get("task")
    if not isinstance(task, str) or not task.strip():
        errors.append(f"actor frame 'task' must be a non-empty str, got {task!r}")

    state = frame.get("observation.state")
    if not isinstance(state, torch.Tensor):
        errors.append("actor frame 'observation.state' missing or not a torch.Tensor")
    else:
        if state.dtype != torch.float32:
            errors.append(f"actor frame 'observation.state' dtype={state.dtype} (expected torch.float32)")
        if state.ndim not in (1, 2) or state.shape[-1] != expected_state_dim:
            errors.append(
                f"actor frame 'observation.state' shape={tuple(state.shape)} (expected ({expected_state_dim},))"
            )
        if not torch.isfinite(state).all():
            errors.append("actor frame 'observation.state' contains NaN/Inf")

    for img_key in expected_image_keys:
        img = frame.get(img_key)
        if not isinstance(img, torch.Tensor):
            errors.append(f"actor frame missing required image key {img_key!r}")
            continue
        if img.dtype != torch.float32:
            errors.append(f"actor frame {img_key!r} dtype={img.dtype} (expected torch.float32 in [0, 1])")
        if img.ndim not in (3, 4) or img.shape[-3] != 3:
            errors.append(f"actor frame {img_key!r} shape={tuple(img.shape)} (expected CHW (3, H, W))")
        if not torch.isfinite(img).all():
            errors.append(f"actor frame {img_key!r} contains NaN/Inf")
        else:
            vmin, vmax = float(img.min().item()), float(img.max().item())
            if vmin < -1e-4 or vmax > 1.0 + 1e-4:
                errors.append(f"actor frame {img_key!r} values [{vmin:.3f}, {vmax:.3f}] outside [0.0, 1.0]")

    if preprocessed_batch is not None:
        if expected_state_dtype is not None:
            b_state = preprocessed_batch.get("observation.state")
            if isinstance(b_state, torch.Tensor) and b_state.dtype != expected_state_dtype:
                errors.append(
                    f"preprocessed 'observation.state' dtype={b_state.dtype} does not match "
                    f"model state_proj dtype={expected_state_dtype}"
                )
        for img_key in expected_image_keys:
            if img_key not in preprocessed_batch:
                errors.append(f"preprocessed batch missing expected image key {img_key!r}")

    if errors:
        raise InputValidationError("Invalid actor inputs:\n- " + "\n- ".join(errors))

    return summarize_batch(preprocessed_batch if preprocessed_batch is not None else frame)
