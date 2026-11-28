"""Modal-compatible telemetry logger for inputs, outputs, latency, and CPU+GPU memory."""

from __future__ import annotations

import base64
import datetime as dt
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import psutil

from .config import LoggingConfig


def _cuda_sync(enabled: bool) -> None:
    if not enabled:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _memory_snapshot_mb() -> dict[str, float]:
    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    gpu_alloc = 0.0
    gpu_peak = 0.0
    gpu_reserved = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            gpu_alloc = torch.cuda.memory_allocated() / (1024 * 1024)
            gpu_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
            gpu_reserved = torch.cuda.memory_reserved() / (1024 * 1024)
    except ImportError:
        pass
    return {
        "gpu_allocated": round(gpu_alloc, 2),
        "gpu_peak_allocated": round(gpu_peak, 2),
        "gpu_reserved": round(gpu_reserved, 2),
        "cpu_rss": round(rss_mb, 2),
        "combined_cpu_plus_gpu_peak": round(rss_mb + gpu_peak, 2),
    }


@dataclass
class CallTimer:
    sync_cuda: bool
    t0: float = 0.0
    t_infer_start: float = 0.0
    t_infer_end: float = 0.0
    t_end: float = 0.0

    def start(self) -> None:
        _cuda_sync(self.sync_cuda)
        self.t0 = time.perf_counter()

    def mark_inference_start(self) -> None:
        _cuda_sync(self.sync_cuda)
        self.t_infer_start = time.perf_counter()

    def mark_inference_end(self) -> None:
        _cuda_sync(self.sync_cuda)
        self.t_infer_end = time.perf_counter()

    def stop(self) -> dict[str, float]:
        _cuda_sync(self.sync_cuda)
        self.t_end = time.perf_counter()
        if self.t_infer_start == 0.0:
            self.t_infer_start = self.t0
        if self.t_infer_end == 0.0:
            self.t_infer_end = self.t_end
        return {
            "preprocess": round((self.t_infer_start - self.t0) * 1000.0, 2),
            "inference": round((self.t_infer_end - self.t_infer_start) * 1000.0, 2),
            "postprocess": round((self.t_end - self.t_infer_end) * 1000.0, 2),
            "total": round((self.t_end - self.t0) * 1000.0, 2),
        }


class TelemetryLogger:
    """Streams one JSONL record per planner/actor call to disk (or Modal Volume)."""

    def __init__(
        self,
        config: LoggingConfig,
        commit_fn: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.commit_fn = commit_fn
        self._episode_act_s: dict[str, float] = {}
        self._run_dir = Path(config.log_dir) / config.run_id
        self._frames_dir = self._run_dir / "frames"
        if config.enabled:
            self._run_dir.mkdir(parents=True, exist_ok=True)
            if config.save_images:
                self._frames_dir.mkdir(parents=True, exist_ok=True)

    def reset_episode(self, episode_id: str) -> None:
        self._episode_act_s[episode_id] = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass

    def add_act_elapsed(self, episode_id: str, elapsed_s: float) -> float:
        total = self._episode_act_s.get(episode_id, 0.0) + elapsed_s
        self._episode_act_s[episode_id] = total
        return total

    def _save_frames(self, episode_id: str, step: int, obs: dict[str, Any], tag: str) -> dict[str, str]:
        if not (self.config.enabled and self.config.save_images):
            return {}
        refs: dict[str, str] = {}
        safe_ep = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(episode_id))
        for group in ("images", "goal"):
            views = obs.get(group) or {}
            for view, payload in views.items():
                if not isinstance(payload, str):
                    continue
                fname = f"{safe_ep}_s{step}_{tag}_{group}_{view}.jpg"
                fpath = self._frames_dir / fname
                if not fpath.exists():
                    fpath.write_bytes(base64.b64decode(payload))
                refs[f"{group}.{view}"] = f"frames/{fname}"
        return refs

    def log_call(
        self,
        *,
        component: str,
        model: str,
        obs: dict[str, Any],
        sub_instruction: str,
        outputs: dict[str, Any],
        latency_ms: dict[str, float],
        extra_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not self.config.enabled:
            return None

        episode_id = str(obs.get("episode_id", "unknown"))
        step = int(obs.get("step", -1))
        proprio = obs.get("proprio") or {}
        cum_s = round(self._episode_act_s.get(episode_id, 0.0), 4)

        inputs: dict[str, Any] = {
            "instruction": obs.get("instruction"),
            "sub_instruction": sub_instruction,
            "joint_pos": proprio.get("joint_pos"),
            "gripper": proprio.get("gripper"),
            "image_refs": self._save_frames(episode_id, step, obs, component),
        }
        if extra_inputs:
            inputs.update(extra_inputs)

        record = {
            "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "run_id": self.config.run_id,
            "episode_id": episode_id,
            "task_id": obs.get("task_id"),
            "step": step,
            "component": component,
            "model": model,
            "inputs": inputs,
            "outputs": outputs,
            "latency_ms": {
                **latency_ms,
                "episode_act_cumulative_s": cum_s,
                "act_budget_remaining_s": round(self.config.act_budget_seconds - cum_s, 4),
            },
            "memory_mb": _memory_snapshot_mb(),
        }

        safe_ep = "".join(c if c.isalnum() or c in "-_" else "_" for c in episode_id)
        log_file = self._run_dir / f"{safe_ep}.jsonl"
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def commit(self) -> None:
        if self.config.enabled and self.commit_fn is not None:
            self.commit_fn()
