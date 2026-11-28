"""No-op planner for actor-only baselines and ablations."""

from __future__ import annotations

from typing import Any

from ..interfaces import SystemTwo, PlanResult, register_planner


@register_planner("noop")
class NoopPlanner(SystemTwo):
    def _act(self, obs: dict[str, Any], prev_plan: PlanResult | None) -> PlanResult:
        instruction = str(obs.get("instruction", ""))
        return PlanResult(
            actor_instruction=instruction,
            scene_summary="noop planner (direct instruction passthrough)",
            plan=[{"id": 0, "subtask": instruction}],
            current_step_index=0,
            current_step_status="in_progress",
            raw_text="",
        )
