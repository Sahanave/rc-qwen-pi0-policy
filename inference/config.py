"""Typed configuration loader for the planner + actor pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

TRAINING_IDEAS_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = TRAINING_IDEAS_ROOT / "configs" / "pipeline.yaml"
ActionFormat = Literal["absolute", "delta"]


@dataclass
class PlannerConfig:
    type: str = "qwen_vl"
    model_path: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    prompt_file: str = "configs/prompts/qwen_planner_v1.txt"
    system_prompt: str | None = None
    use_goal_views: bool = True
    views: tuple[str, ...] = ("left", "right", "wrist")
    goal_views: tuple[str, ...] = ("left", "right")
    replan_every_chunks: int = 4
    replan_on_gripper_change: bool = True
    max_new_tokens: int = 256
    temperature: float = 0.0
    device: str = "auto"
    min_replan_interval_chunks: int = 1
    disabled: bool = False
    camera_calibration_path: str | None = None

    def resolve_prompt(self, base_dir: Path | None = None) -> str:
        if self.system_prompt:
            return self.system_prompt
        root = base_dir or TRAINING_IDEAS_ROOT
        p = Path(self.prompt_file)
        if not p.is_absolute():
            p = root / p
        return p.read_text(encoding="utf-8").strip()


@dataclass
class ActorConfig:
    type: str = "lerobot_pi0"
    model_path: str = "lerobot/pi0_base"
    dtype: str = "bfloat16"
    chunk_size: int = 16
    num_denoising_steps: int = 10
    action_mode: str | None = None
    max_joint_delta: float = 0.05
    camera_keys: dict[str, str] | None = None
    omitted_camera_keys: tuple[str, ...] = ()
    num_action_samples: int = 1
    device: str = "auto"
    action_format: ActionFormat | None = None

    def __post_init__(self) -> None:
        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int) or not 1 <= self.chunk_size <= 16:
            raise ValueError(f"actor.chunk_size must be an int in 1..16 (schema v3), got {self.chunk_size!r}")
        if isinstance(self.num_denoising_steps, bool) or not isinstance(self.num_denoising_steps, int) or self.num_denoising_steps < 1:
            raise ValueError(f"actor.num_denoising_steps must be an int >= 1, got {self.num_denoising_steps!r}")
        if isinstance(self.num_action_samples, bool) or not isinstance(self.num_action_samples, int) or self.num_action_samples < 1:
            raise ValueError(f"actor.num_action_samples must be an int >= 1, got {self.num_action_samples!r}")
        if self.action_mode not in (None, "abs_to_delta", "delta_direct"):
            raise ValueError(f"unsupported actor.action_mode: {self.action_mode!r}")
        if self.action_format not in (None, "absolute", "delta"):
            raise ValueError(f"unsupported actor.action_format: {self.action_format!r}")
        if self.action_mode and self.action_format and self.action_format != self.legacy_action_format:
            raise ValueError("actor.action_format and actor.action_mode disagree")
        if self.camera_keys is None:
            self.camera_keys = {
                "lerobot_pi0": {
                    "left": "observation.images.base_0_rgb",
                    "wrist": "observation.images.left_wrist_0_rgb",
                    "right": "observation.images.right_wrist_0_rgb",
                },
                "lerobot_smolvla": {
                    view: f"observation.images.{view}" for view in ("wrist", "left", "right")
                },
            }.get(self.type, {})

    @property
    def legacy_action_format(self) -> ActionFormat:
        return "delta" if self.action_mode == "delta_direct" else "absolute"

    @property
    def resolved_action_format(self) -> ActionFormat:
        if self.action_format is not None:
            return self.action_format
        if self.action_mode is not None:
            return self.legacy_action_format
        return "delta" if self.type == "mock" else "absolute"


@dataclass
class LoggingConfig:
    enabled: bool = True
    run_id: str = "qwen_pi0_dev"
    log_dir: str = "/vol/logs"
    save_images: bool = True
    sync_cuda_for_timing: bool = True
    act_budget_seconds: float = 90.0


@dataclass
class PipelineConfig:
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    actor: ActorConfig = field(default_factory=ActorConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    base_dir: Path = field(default_factory=lambda: TRAINING_IDEAS_ROOT)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    clean = dict(data)
    if cls is PlannerConfig:
        if "views" in clean and isinstance(clean["views"], list):
            clean["views"] = tuple(clean["views"])
        if "goal_views" in clean and isinstance(clean["goal_views"], list):
            clean["goal_views"] = tuple(clean["goal_views"])
    elif cls is ActorConfig:
        if "omitted_camera_keys" in clean and isinstance(clean["omitted_camera_keys"], list):
            clean["omitted_camera_keys"] = tuple(clean["omitted_camera_keys"])
    return cls(**clean)


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load pipeline YAML config, honoring RC_PIPELINE_CONFIG and RC_WEIGHTS_DIR overrides."""
    cfg_path = Path(path or os.environ.get("RC_PIPELINE_CONFIG") or DEFAULT_CONFIG_PATH)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    base_dir = cfg_path.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent

    planner = _merge_dataclass(PlannerConfig, raw.get("planner"))
    actor = _merge_dataclass(ActorConfig, raw.get("actor"))
    logging_cfg = _merge_dataclass(LoggingConfig, raw.get("logging"))

    # Optional environment overrides for quick sweeps or offline judged runs.
    if os.environ.get("RC_DISABLE_PLANNER") == "1":
        planner.disabled = True
    if os.environ.get("RC_PLANNER_MODEL_PATH"):
        planner.model_path = os.environ["RC_PLANNER_MODEL_PATH"]
    if os.environ.get("RC_ACTOR_MODEL_PATH"):
        actor.model_path = os.environ["RC_ACTOR_MODEL_PATH"]
    if os.environ.get("RC_LOG_DIR"):
        logging_cfg.log_dir = os.environ["RC_LOG_DIR"]
    if os.environ.get("RC_RUN_ID"):
        logging_cfg.run_id = os.environ["RC_RUN_ID"]
    if os.environ.get("RC_LOGGING_ENABLED") is not None:
        logging_cfg.enabled = os.environ["RC_LOGGING_ENABLED"].lower() in ("1", "true", "yes")

    return PipelineConfig(planner=planner, actor=actor, logging=logging_cfg, base_dir=base_dir)
