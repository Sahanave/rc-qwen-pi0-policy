"""No-op planner for actor-only baselines and ablations."""

from __future__ import annotations

from typing import Any

from ..interfaces import BasePlanner, PlanResult, register_planner


@register_planner("noop")
class NoopPlanner(BasePlanner):
    def load(self) -> None:
        return None

    def plan(self, obs: dict[str, Any], prev_plan: PlanResult | None) -> PlanResult:
        instruction = str(obs.get("instruction", ""))
        return PlanResult(
            actor_instruction=instruction,
            scene_summary="noop planner (direct instruction passthrough)",
            plan=[{"id": 0, "subtask": instruction}],
            current_step_index=0,
            current_step_status="in_progress",
            raw_text="",
        )
