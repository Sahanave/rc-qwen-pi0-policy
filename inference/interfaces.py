"""Pluggable planner/actor interfaces, registries, and UR12e action safety utilities."""

from __future__ import annotations

import base64
import io
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .config import ActorConfig, PlannerConfig

# Match engine/rc_engine/embodiment.py HOME_Q and docs/api.md joint limits.
HOME_Q: tuple[float, ...] = (
    -2.932028,
    -1.278959,
    -2.076159,
    -1.365526,
    1.570474,
    0.615173307,
)
JOINT_TARGET_LIMITS: tuple[float, ...] = (
    6.28319,
    6.28319,
    2.792526803190927,  # elbow ±160°
    6.28319,
    6.28319,
    6.28319,
)
MAX_JOINT_DELTA = 0.05


@dataclass
class PlanResult:
    actor_instruction: str
    scene_summary: str = ""
    plan: list[dict[str, Any]] = field(default_factory=list)
    current_step_index: int = 0
    current_step_status: str = "in_progress"
    raw_text: str = ""
    parse_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_summary": self.scene_summary,
            "plan": self.plan,
            "current_step_index": self.current_step_index,
            "current_step_status": self.current_step_status,
            "actor_instruction": self.actor_instruction,
            "parse_error": self.parse_error,
        }


@dataclass
class ActorResult:
    actions: list[dict[str, Any]]  # list of schema v3 joint_delta dicts (len 1..16)
    raw_actions: list[list[float]] = field(default_factory=list)
    clamped_joints: int = 0


class TargetTracker:
    """Tracks the simulator's commanded joint target starting from HOME_Q.

    Per docs/api.md, each applied joint_delta adds to the commanded target (not joint_pos),
    clamped per-step to ±max_joint_delta and per-joint to JOINT_TARGET_LIMITS.
    """

    def __init__(self, max_joint_delta: float = MAX_JOINT_DELTA) -> None:
        self.max_joint_delta = max_joint_delta
        self.target: list[float] = list(HOME_Q)

    def reset(self) -> None:
        self.target = list(HOME_Q)

    def apply_delta(self, raw_delta: list[float], gripper: float) -> tuple[dict[str, Any], int]:
        clamped = 0
        out_delta: list[float] = []
        for i in range(6):
            v = float(raw_delta[i])
            if not math.isfinite(v):
                v = 0.0
                clamped += 1
            step_c = max(-self.max_joint_delta, min(self.max_joint_delta, v))
            if step_c != v:
                clamped += 1
            new_t = self.target[i] + step_c
            lim = JOINT_TARGET_LIMITS[i]
            lim_t = max(-lim, min(lim, new_t))
            if lim_t != new_t:
                clamped += 1
                step_c = lim_t - self.target[i]
            self.target[i] = lim_t
            out_delta.append(step_c)
        g = float(gripper) if math.isfinite(float(gripper)) else 0.0
        g = max(0.0, min(1.0, g))
        return {"type": "joint_delta", "values": out_delta, "gripper": g}, clamped

    def abs_target_to_delta(self, abs_joints: list[float], gripper: float) -> tuple[dict[str, Any], int]:
        raw_delta = [float(abs_joints[i]) - self.target[i] for i in range(6)]
        return self.apply_delta(raw_delta, gripper)


def decode_jpeg_pil(b64_payload: str) -> Image.Image:
    """Decode a base64 JPEG payload from an observation into an RGB PIL Image."""
    raw = base64.b64decode(b64_payload, validate=True)
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def resolve_torch_dtype(dtype_name: str) -> Any:
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"unsupported dtype: {dtype_name!r}")
    return mapping[dtype_name]


class BasePlanner(ABC):
    def __init__(self, config: PlannerConfig, system_prompt: str) -> None:
        self.config = config
        self.system_prompt = system_prompt

    @abstractmethod
    def load(self) -> None: ...

    def reset(self) -> None:
        pass

    @abstractmethod
    def plan(self, obs: dict[str, Any], prev_plan: PlanResult | None) -> PlanResult: ...


class BaseActor(ABC):
    def __init__(self, config: ActorConfig) -> None:
        self.config = config
        self.tracker = TargetTracker(max_joint_delta=config.max_joint_delta)

    @abstractmethod
    def load(self) -> None: ...

    def reset(self) -> None:
        self.tracker.reset()

    @abstractmethod
    def predict_chunk(self, obs: dict[str, Any], sub_instruction: str) -> ActorResult: ...


PLANNER_REGISTRY: dict[str, type[BasePlanner]] = {}
ACTOR_REGISTRY: dict[str, type[BaseActor]] = {}


def register_planner(name: str):
    def _wrap(cls: type[BasePlanner]) -> type[BasePlanner]:
        PLANNER_REGISTRY[name] = cls
        return cls

    return _wrap


def register_actor(name: str):
    def _wrap(cls: type[BaseActor]) -> type[BaseActor]:
        ACTOR_REGISTRY[name] = cls
        return cls

    return _wrap
