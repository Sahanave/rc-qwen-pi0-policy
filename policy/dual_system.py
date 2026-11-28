"""Judged-runtime Policy wrapper loading /weights/qwen and /weights/pi0 completely offline.

When preparing the submission GitHub repo, copy `training-ideas/submission/manifest.json`,
`training-ideas/submission/policy/`, `training-ideas/configs/`, and `training-ideas/inference/`
into the repo root (alongside `starter/scripts/` and `starter/rc_sdk/`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rc_sdk.policy import Policy

from inference.config import load_config
from inference.pipeline import DualSystemPolicy


class DualSystemSubmissionPolicy(Policy):
    """rc_sdk.policy.Policy entry point for the offline judged container."""

    def __init__(self) -> None:
        self._inner: DualSystemPolicy | None = None

    def load(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        weights_root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        cfg = load_config()
        cfg.planner.model_path = str(weights_root / "qwen")
        cfg.actor.model_path = str(weights_root / "pi0")
        cfg.planner.min_replan_interval_chunks = 8
        cfg.planner.replan_every_chunks = 12
        cfg.logging.enabled = False

        self._inner = DualSystemPolicy(config=cfg)
        self._inner.load()

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self._inner is None:
            raise RuntimeError("DualSystemSubmissionPolicy.load() must be called before act()")
        return self._inner.act(obs)
