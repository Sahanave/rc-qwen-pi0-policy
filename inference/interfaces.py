"""Pluggable planner/actor interfaces, registries, and UR12e action safety utilities."""

from __future__ import annotations

import base64
import io
import math
import os
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, final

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
ImageBoxes = dict[str, dict[str, tuple[int, int, int, int]]]


@dataclass
class PlanResult:
    actor_instruction: str
    scene_summary: str = ""
    plan: list[dict[str, Any]] = field(default_factory=list)
    current_step_index: int = 0
    current_step_status: str = "in_progress"
    raw_text: str = ""
    parse_error: str | None = None
    image_boxes: ImageBoxes = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_summary": self.scene_summary,
            "plan": self.plan,
            "current_step_index": self.current_step_index,
            "current_step_status": self.current_step_status,
            "actor_instruction": self.actor_instruction,
            "parse_error": self.parse_error,
            **({"image_boxes": self.image_boxes} if self.image_boxes else {}),
        }


@dataclass
class ActorResult:
    actions: list[dict[str, Any]]  # list of schema v3 joint_delta dicts (len 1..16)
    raw_actions: list[list[float]] = field(default_factory=list)
    clamped_joints: int = 0


@dataclass(frozen=True)
class ModelLoadConfig:
    model_path: str
    device: str
    dtype: str


@contextmanager
def offline_loading() -> Iterator[None]:
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    previous = {key: os.environ.get(key) for key in keys}
    os.environ.update(dict.fromkeys(keys, "1"))
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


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


class SystemTwo(ABC):
    """Optional planner that turns a policy observation into an actor instruction."""

    uses_prompt = True
    runs_every_chunk = False

    def __init__(self, config: PlannerConfig, system_prompt: str) -> None:
        self.config = config
        self.system_prompt = system_prompt
        self._loaded = False

    @property
    def required_views(self) -> tuple[str, ...]:
        return self.config.views

    @property
    def required_goal_views(self) -> tuple[str, ...]:
        return self.config.goal_views if self.config.use_goal_views else ()

    def load(self) -> None:
        self._loaded = False
        with offline_loading():
            self._load(ModelLoadConfig(self.config.model_path, resolve_device(self.config.device), self.config.dtype))
        self._loaded = True

    def _load(self, model: ModelLoadConfig) -> None:
        pass

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, Any], prev_plan: PlanResult | None = None) -> PlanResult:
        if not self._loaded:
            raise RuntimeError(f"{type(self).__name__}.load() must be called before act()")
        return self._act(obs, prev_plan)

    def plan(self, obs: dict[str, Any], prev_plan: PlanResult | None) -> PlanResult:
        return self.act(obs, prev_plan)

    @abstractmethod
    def _act(self, obs: dict[str, Any], prev_plan: PlanResult | None) -> PlanResult: ...


class SystemOne(ABC):
    """Actor that converts model output rows into speed-limited robot actions."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if any(name in cls.__dict__ for name in ("act", "load", "predict_chunk", "_to_schema_actions")):
            raise TypeError("Actors must implement _load and _predict_rows, not override the actor interface")

    def __init__(self, config: ActorConfig) -> None:
        from .actors.ur12e_limits import UR12eTargetTracker

        self.config = config
        if not math.isfinite(config.max_joint_delta) or config.max_joint_delta <= 0:
            raise ValueError("actor.max_joint_delta must be finite and positive")
        self.tracker = UR12eTargetTracker(max_joint_delta=min(config.max_joint_delta, MAX_JOINT_DELTA))
        self._loaded = False

    @final
    def load(self) -> None:
        self._loaded = False
        with offline_loading():
            self._load(ModelLoadConfig(self.config.model_path, resolve_device(self.config.device), self.config.dtype))
            self.validate()
            self.reset()
        self._loaded = True

    @abstractmethod
    def _load(self, model: ModelLoadConfig) -> None: ...

    def validate(self) -> None:
        pass

    def _validate_camera_keys(self, image_features: Mapping[str, Any]) -> None:
        configured = self.config.camera_keys or {}
        omitted_list = self.config.omitted_camera_keys or ()
        omitted = set(omitted_list)
        expected = set(image_features)
        mapped = set(configured.values())
        if (not expected or not configured
                or len(omitted) != len(omitted_list)
                or not omitted <= expected
                or bool(mapped & omitted)
                or (mapped | omitted) != expected
                or len(configured) != len(mapped)
                or not configured.keys() <= {"left", "right", "wrist"}):
            raise ValueError(
                "actor.camera_keys must map each checkpoint image feature exactly once: "
                f"configured {configured!r}, omitted {sorted(omitted)!r}, checkpoint expects {sorted(expected)!r}"
            )

    @staticmethod
    def _validate_checkpoint_path(source: str) -> None:
        if not (Path(source) / "model.safetensors").is_file():
            raise FileNotFoundError(f"Actor requires a local checkpoint with model.safetensors: {source}")

    def reset(self) -> None:
        self.tracker.reset()

    @abstractmethod
    def _predict_rows(self, obs: dict[str, Any], instruction: str) -> list[list[float]]: ...

    @final
    def act(self, obs: dict[str, Any], instruction: str) -> ActorResult:
        if not self._loaded:
            raise RuntimeError(f"{type(self).__name__}.load() must be called before act()")
        return self._to_schema_actions(self._predict_rows(obs, instruction))

    @final
    def predict_chunk(self, obs: dict[str, Any], sub_instruction: str) -> ActorResult:
        warnings.warn("predict_chunk() is deprecated; use act()", DeprecationWarning, stacklevel=2)
        return self.act(obs, sub_instruction)

    @final
    def _to_schema_actions(self, rows: Sequence[Sequence[float]]) -> ActorResult:
        if not 1 <= len(rows) <= self.config.chunk_size or any(len(row) != 7 for row in rows):
            raise ValueError("Actor must return 1..chunk_size rows of six joint values and one gripper value")
        raw = [[float(value) for value in row] for row in rows]
        convert = (self.tracker.abs_target_to_delta if self.config.resolved_action_format == "absolute"
                   else self.tracker.apply_delta)
        actions, clamped_joints = [], 0
        for row in raw:
            action, clamped = convert(row[:6], row[6])
            actions.append(action)
            clamped_joints += clamped
        return ActorResult(actions=actions, raw_actions=raw, clamped_joints=clamped_joints)


BaseActor = SystemOne
BasePlanner = SystemTwo

PLANNER_REGISTRY: dict[str, type[SystemTwo]] = {}
ACTOR_REGISTRY: dict[str, type[SystemOne]] = {}


def register_planner(name: str):
    def _wrap(cls: type[SystemTwo]) -> type[SystemTwo]:
        PLANNER_REGISTRY[name] = cls
        return cls

    return _wrap


def register_actor(name: str):
    def _wrap(cls: type[SystemOne]) -> type[SystemOne]:
        ACTOR_REGISTRY[name] = cls
        return cls

    return _wrap
