"""Mock actor for fast CPU unit tests and dry-run pipeline verification."""

from __future__ import annotations

from typing import Any

from ..interfaces import ActorResult, BaseActor, register_actor


@register_actor("mock")
class MockActor(BaseActor):
    def load(self) -> None:
        self.reset()

    def predict_chunk(self, obs: dict[str, Any], sub_instruction: str) -> ActorResult:
        gripper = float((obs.get("proprio") or {}).get("gripper", 1.0))
        actions: list[dict[str, Any]] = []
        raw_rows: list[list[float]] = []
        total_clamped = 0
        for i in range(self.config.chunk_size):
            raw_delta = [0.001 * (i + 1), 0.0, -0.001, 0.0, 0.0, 0.0]
            act, clamped = self.tracker.apply_delta(raw_delta, gripper)
            actions.append(act)
            raw_rows.append(raw_delta + [gripper])
            total_clamped += clamped
        return ActorResult(actions=actions, raw_actions=raw_rows, clamped_joints=total_clamped)
