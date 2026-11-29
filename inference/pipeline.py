"""Config-driven DualSystemPolicy wiring SystemTwo + SystemOne + TelemetryLogger."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

# Register built-in planners and actors on import.
from . import actors as _actors  # noqa: F401
from . import planners as _planners  # noqa: F401
from .box_overlay import with_box_overlays
from .config import PipelineConfig, load_config
from .interfaces import ACTOR_REGISTRY, PLANNER_REGISTRY, PlanResult, SystemOne, SystemTwo
from .telemetry import CallTimer, TelemetryLogger
from .validation import validate_observation

try:
    from rc_sdk.policy import Policy as _BasePolicy
except ImportError:  # allows standalone use outside rc_sdk checkout
    class _BasePolicy:  # type: ignore[no-redef]
        def load(self) -> None: ...
        def act(self, obs: dict[str, Any]) -> dict[str, Any]: ...


def build_planner(config: PipelineConfig) -> SystemTwo:
    cls = PLANNER_REGISTRY.get(config.planner.type)
    if cls is None:
        raise ValueError(
            f"unknown planner.type={config.planner.type!r}; available: {sorted(PLANNER_REGISTRY)}"
        )
    planner_cfg = config.planner
    prompt = planner_cfg.resolve_prompt(base_dir=config.base_dir) if cls.uses_prompt else ""
    if planner_cfg.camera_calibration_path is not None:
        planner_cfg = replace(
            planner_cfg, camera_calibration_path=str(config.base_dir / planner_cfg.camera_calibration_path),
        )
    return cls(planner_cfg, prompt)


def build_actor(config: PipelineConfig) -> SystemOne:
    cls = ACTOR_REGISTRY.get(config.actor.type)
    if cls is None:
        raise ValueError(
            f"unknown actor.type={config.actor.type!r}; available: {sorted(ACTOR_REGISTRY)}"
        )
    return cls(config.actor)


class DualSystemPolicy(_BasePolicy):
    """rc_sdk-compatible Policy running a low-frequency VLM planner and high-frequency chunking actor."""

    def __init__(
        self,
        config: PipelineConfig | str | Path | None = None,
        commit_fn: Callable[[], None] | None = None,
    ) -> None:
        self.config: PipelineConfig = (
            config if isinstance(config, PipelineConfig) else load_config(config)
        )
        self.planner = None if self.config.planner.disabled else build_planner(self.config)
        self.actor: SystemOne = build_actor(self.config)
        self.telemetry = TelemetryLogger(self.config.logging, commit_fn=commit_fn)

        self._episode_id: str | None = None
        self._chunks_since_plan: int = 0
        self._last_plan: PlanResult | None = None
        self._last_gripper_closed: bool | None = None
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None

    def load(self) -> None:
        if self.planner is not None:
            self.planner.load()
        self.actor.load()

    def _reset_episode(self, episode_id: str) -> None:
        self._episode_id = episode_id
        self._chunks_since_plan = 0
        self._last_plan = None
        self._last_gripper_closed = None
        self._memo = None
        if self.planner is not None:
            self.planner.reset()
        self.actor.reset()
        self.telemetry.reset_episode(episode_id)

    def _should_replan(self, obs: dict[str, Any]) -> bool:
        if self._last_plan is None or int(obs.get("step", 0)) == 0 or self.planner.runs_every_chunk:
            return True
        if self._chunks_since_plan < self.config.planner.min_replan_interval_chunks:
            return False
        if self._last_plan.current_step_status in ("done", "retry"):
            return True
        if self._chunks_since_plan >= max(1, self.config.planner.replan_every_chunks):
            return True
        if self.config.planner.replan_on_gripper_change:
            gripper_closed = float((obs.get("proprio") or {}).get("gripper", 1.0)) < 0.5
            if self._last_gripper_closed is not None and gripper_closed != self._last_gripper_closed:
                return True
        return False

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id = str(obs.get("episode_id", ""))
        step = obs.get("step")
        if self._memo is not None and self._memo[0] == episode_id and self._memo[1] == step:
            return self._memo[2]
        if episode_id != self._episode_id or step == 0:
            self._reset_episode(episode_id)

        uses_planner_views = self.planner is not None and self.config.planner.type != "noop"
        actor_views = tuple(self.config.actor.camera_keys or ())
        planner_views = self.planner.required_views if uses_planner_views else ()
        obs_spec = validate_observation(
            obs,
            required_views=tuple(dict.fromkeys((*planner_views, *actor_views))),
            require_goal_views=self.planner.required_goal_views if uses_planner_views else (),
        )

        t_act_start = time.perf_counter()
        sync_cuda = self.config.logging.sync_cuda_for_timing

        if self.planner is not None and self._should_replan(obs):
            p_timer = CallTimer(sync_cuda=sync_cuda)
            p_timer.start()
            p_timer.mark_inference_start()
            plan_res = self.planner.act(obs, self._last_plan)
            p_timer.mark_inference_end()
            p_latency = p_timer.stop()

            self._last_plan = plan_res
            self._chunks_since_plan = 0
            self.telemetry.add_act_elapsed(episode_id, p_latency["total"] / 1000.0)
            self.telemetry.log_call(
                component="planner",
                model=self.config.planner.model_path,
                obs=obs,
                sub_instruction=plan_res.actor_instruction,
                outputs={
                    "raw_text": plan_res.raw_text,
                    "parsed_plan": plan_res.to_dict(),
                },
                latency_ms=p_latency,
                extra_inputs={
                    "obs_spec": obs_spec,
                    "tensor_spec": getattr(self.planner, "last_input_spec", None),
                },
            )

        sub_instruction = self._last_plan.actor_instruction if self._last_plan is not None else obs["instruction"]

        a_timer = CallTimer(sync_cuda=sync_cuda)
        a_timer.start()
        a_timer.mark_inference_start()
        actor_obs = with_box_overlays(obs, self._last_plan.image_boxes) if self._last_plan is not None else obs
        actor_res = self.actor.act(actor_obs, sub_instruction)
        a_timer.mark_inference_end()
        a_latency = a_timer.stop()

        self._chunks_since_plan += 1
        self._last_gripper_closed = float((obs.get("proprio") or {}).get("gripper", 1.0)) < 0.5

        if len(actor_res.actions) == 1:
            response: dict[str, Any] = actor_res.actions[0]
        else:
            response = {
                "type": "action_chunk",
                "chunk_len": len(actor_res.actions),
                "actions": actor_res.actions,
            }

        total_act_elapsed = time.perf_counter() - t_act_start
        # Record only the actor portion above what planner already added.
        self.telemetry.add_act_elapsed(episode_id, max(0.0, a_latency["total"] / 1000.0))
        self.telemetry.log_call(
            component="actor",
            model=self.config.actor.model_path,
            obs=actor_obs,
            sub_instruction=sub_instruction,
            outputs={
                "chunk_len": len(actor_res.actions),
                "raw_actions": actor_res.raw_actions,
                "action_response": response,
                "clamped_joints": actor_res.clamped_joints,
                "act_wall_ms": round(total_act_elapsed * 1000.0, 2),
            },
            latency_ms=a_latency,
            extra_inputs={
                "obs_spec": obs_spec,
                "tensor_spec": getattr(self.actor, "last_input_spec", None),
            },
        )

        self._memo = (episode_id, step, response)
        return response

    def flush_logs(self) -> None:
        self.telemetry.commit()
