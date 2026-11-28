"""Mock actor for fast CPU unit tests and dry-run pipeline verification."""

from __future__ import annotations

from typing import Any

from ..interfaces import SystemOne, ModelLoadConfig, register_actor


@register_actor("mock")
class MockActor(SystemOne):
    def _load(self, model: ModelLoadConfig) -> None:
        pass

    def validate(self) -> None:
        if self.config.resolved_action_format != "delta":
            raise ValueError("The mock actor emits delta actions")

    def _predict_rows(self, obs: dict[str, Any], instruction: str) -> list[list[float]]:
        gripper = float((obs.get("proprio") or {}).get("gripper", 1.0))
        return [[0.001 * (i + 1), 0.0, -0.001, 0.0, 0.0, 0.0, gripper] for i in range(self.config.chunk_size)]
