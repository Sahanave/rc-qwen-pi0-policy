"""Qwen VLM high-level planner (Qwen2.5-VL / Qwen3-VL via transformers SDPA)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from ..interfaces import (
    BasePlanner,
    PlanResult,
    decode_jpeg_pil,
    register_planner,
    resolve_device,
    resolve_torch_dtype,
)
from ..validation import validate_planner_inputs

USER_TEMPLATE = (
    "Task instruction: {instruction}\n"
    "Episode step: {step} / 1200\n"
    "Gripper opening (0=closed, 1=open): {gripper:.2f}\n"
    "Previous plan JSON: {prev_plan_json}\n"
    "Current sub-task index: {current_step_index}\n\n"
    "Images attached in order: {image_order}.\n"
    "Update the JSON plan and status."
)


def parse_planner_json(raw_text: str, fallback_instruction: str) -> PlanResult:
    """Extract strict JSON from Qwen output, falling back safely on parse errors."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else cleaned
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        data = json.loads(candidate)
        if not isinstance(data, dict):
            raise ValueError("planner output JSON must be an object")
        actor_instr = str(data.get("actor_instruction") or "").strip() or fallback_instruction
        plan_list = data.get("plan") if isinstance(data.get("plan"), list) else []
        return PlanResult(
            actor_instruction=actor_instr,
            scene_summary=str(data.get("scene_summary") or ""),
            plan=plan_list,
            current_step_index=int(data.get("current_step_index") or 0),
            current_step_status=str(data.get("current_step_status") or "in_progress"),
            raw_text=raw_text,
            parse_error=None,
        )
    except Exception as exc:
        return PlanResult(
            actor_instruction=fallback_instruction,
            scene_summary="",
            plan=[],
            current_step_index=0,
            current_step_status="in_progress",
            raw_text=raw_text,
            parse_error=f"{type(exc).__name__}: {exc}",
        )


@register_planner("qwen_vl")
class QwenVLPlanner(BasePlanner):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.processor: Any = None
        self.model: Any = None
        self.device: str = "cpu"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = resolve_device(self.config.device)
        dtype = resolve_torch_dtype(self.config.dtype) if self.device == "cuda" else torch.float32
        offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_path,
            local_files_only=offline,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.config.model_path,
            dtype=dtype,
            attn_implementation=self.config.attn_implementation,
            local_files_only=offline,
        ).to(self.device)
        self.model.eval()

    def _build_images_and_labels(self, obs: dict[str, Any]) -> tuple[list[Any], list[str]]:
        images: list[Any] = []
        labels: list[str] = []
        live = obs.get("images") or {}
        for view in self.config.views:
            if view in live:
                images.append(decode_jpeg_pil(live[view]))
                labels.append(f"live_{view}")
        if self.config.use_goal_views:
            goal = obs.get("goal") or {}
            for view in self.config.goal_views:
                if view in goal:
                    images.append(decode_jpeg_pil(goal[view]))
                    labels.append(f"goal_{view}")
        return images, labels

    def plan(self, obs: dict[str, Any], prev_plan: PlanResult | None) -> PlanResult:
        import torch

        if self.model is None or self.processor is None:
            raise RuntimeError("QwenVLPlanner.load() must be called before plan()")

        images, labels = self._build_images_and_labels(obs)
        prev_json = json.dumps(prev_plan.to_dict()) if prev_plan is not None else "null"
        step_idx = prev_plan.current_step_index if prev_plan is not None else 0
        gripper = float((obs.get("proprio") or {}).get("gripper", 0.0))
        instruction = str(obs.get("instruction", ""))

        user_text = USER_TEMPLATE.format(
            instruction=instruction,
            step=int(obs.get("step", 0)),
            gripper=gripper,
            prev_plan_json=prev_json,
            current_step_index=step_idx,
            image_order=labels,
        )

        user_content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
        user_content.append({"type": "text", "text": user_text})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": user_content},
        ]

        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[prompt_text],
            images=images if images else None,
            return_tensors="pt",
        ).to(self.device)
        self.last_input_spec = validate_planner_inputs(
            inputs,
            expected_device=self.device,
            num_images=len(images),
        )

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": self.config.temperature > 0.0,
        }
        if self.config.temperature > 0.0:
            gen_kwargs["temperature"] = self.config.temperature

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_len:]
        raw_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return parse_planner_json(raw_text, fallback_instruction=instruction)
