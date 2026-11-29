"""Stage A planner for the two public tabletop tasks."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import re
from typing import Any

import numpy as np
import yaml

from ..box_overlay import SIDE_VIEWS, camera_from_xyaxes, projected_box, yaw_rotation
from ..config import TRAINING_IDEAS_ROOT
from ..interfaces import ImageBoxes, ModelLoadConfig, PlanResult, SystemTwo, register_planner
from ._stage_a.geometry import axis_frame

IMAGE_HW = (360, 640)
PRESENCE_THRESHOLD = 0.5
DEFAULT_CALIBRATION = TRAINING_IDEAS_ROOT / "configs" / "perception-cameras.yaml"
WEIGHT_FILES = ("stage-a.json", "stage-a.safetensors", "side-crop.json", "side-crop.safetensors")
CIRCLE = np.linspace(0, 2 * np.pi, 16, endpoint=False)

# Metres; public kit and fixture v3 dimensions.
BOLT_DIMENSIONS = {"bolt_m16x50": (0.008, 0.014, 0.010), "bolt_m30x100": (0.015, 0.027, 0.019)}
FLAT_DIMENSIONS = {"nut_m30": (0.030, 0.0256), "washer_m33": (0.030, 0.005)}
SEAT_RADII = {"bore_m16": 0.018, "hex_m30": 0.034}
NUT_POCKET_DEPTH = 0.013
TRAY_HALF_SIZE = (0.0475, 0.111)
TRAY_WALL_HEIGHT = 0.018


def task_steps(task_id: str, instruction: str) -> list[tuple[str, str]]:
    if task_id == "bolt_to_tray":
        match = re.search(r"\b(bolt|washer)\b", instruction, re.IGNORECASE)
        if match:
            part = {"bolt": "bolt_m30x100", "washer": "washer_m33"}[match[1].lower()]
            return [(part, "tray")]
    if task_id == "bolt_and_nut_to_fixture":
        # The public task accepts either order; follow the instruction's first mentioned part.
        steps = [("bolt_m16x50", "bore_m16"), ("nut_m30", "hex_m30")]
        first = re.search(r"\b(bolt|nut)s?\b", instruction, re.IGNORECASE)
        return steps[::-1] if first and first[1].lower() == "nut" else steps
    return []


def detected_part(scene: dict[str, Any], kind: str) -> dict[str, Any] | None:
    part = scene["parts"].get(kind)
    return part if part is not None and part["presence"] >= PRESENCE_THRESHOLD else None


def ring(normal: np.ndarray, phase: np.ndarray = CIRCLE) -> np.ndarray:
    _, tangent, across = axis_frame(normal)
    return np.cos(phase)[:, None] * tangent + np.sin(phase)[:, None] * across


def part_points(kind: str, part: dict[str, Any]) -> np.ndarray | None:
    if kind in BOLT_DIMENSIONS:
        head, tip = np.asarray(part["head"]), np.asarray(part["tip"])
        axis = head - tip
        length = np.linalg.norm(axis)
        if not np.isfinite(length) or length < 1e-6:
            return None
        shaft_radius, head_radius, head_height = BOLT_DIMENSIONS[kind]
        rim = ring(axis)
        half_head = axis / length * (head_height / 2)
        return np.concatenate((head + half_head + rim * head_radius,
                               head - half_head + rim * head_radius,
                               tip + rim * shaft_radius))

    radius, thickness = FLAT_DIMENSIONS[kind]
    axis = np.asarray(part["axis"])
    if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-6:
        return None
    normal, _, _ = axis_frame(axis)
    rim = np.asarray(part["centre"]) + radius * ring(normal)
    return np.concatenate((rim - normal * thickness / 2, rim + normal * thickness / 2))


def place_points(seat: str, scene: dict[str, Any]) -> np.ndarray:
    centre = scene["seats"][seat]["centre"]
    rotation = yaw_rotation(scene["fixture"][2])
    if seat == "tray":
        # Tray wall and floor bounds relative to the predicted inner floor centre.
        local = np.array(list(product((-0.0515, 0.0475), (-0.115, 0.115), (0, TRAY_WALL_HEIGHT))))
    else:
        radius = SEAT_RADII[seat]
        local = radius * np.column_stack((np.cos(CIRCLE), np.sin(CIRCLE), np.zeros_like(CIRCLE)))
    return local @ rotation.T + centre


def looks_placed(scene: dict[str, Any], part_id: str, seat_id: str) -> bool:
    part = detected_part(scene, part_id)
    if part is None:
        return False
    centre = np.asarray(scene["seats"][seat_id]["centre"])
    if seat_id == "tray":
        anchors = [part["head"], part["tip"]] if part_id in BOLT_DIMENSIONS else [part["centre"]]
        local = (np.asarray(anchors) - centre) @ yaw_rotation(scene["fixture"][2])
        points = part_points(part_id, part)
        return bool(points is not None and np.all(np.abs(local[:, :2]) <= TRAY_HALF_SIZE)
                    and -0.010 <= points[:, 2].min() - centre[2] <= TRAY_WALL_HEIGHT)
    if part_id in BOLT_DIMENSIONS:
        head, tip = np.asarray(part["head"]), np.asarray(part["tip"])
        offset = head - centre
        axis = head - tip
        upright = axis[2] > 0.85 * np.linalg.norm(axis)
        return bool(upright and np.linalg.norm(offset[:2]) < 0.020
                    and abs(offset[2]) < 0.025 and tip[2] < centre[2] - 0.015)
    offset = np.asarray(part["centre"]) - centre
    axis = np.asarray(part["axis"])
    flat = abs(axis[2]) > 0.85 * max(np.linalg.norm(axis), 1e-6)
    # Stage A predicts the pocket mouth; a seated nut rests on the pocket floor.
    seated_height = FLAT_DIMENSIONS[part_id][1] / 2 - NUT_POCKET_DEPTH
    return bool(flat and np.linalg.norm(offset[:2]) < 0.012
                and abs(offset[2] - seated_height) < 0.006)


@register_planner("perception_stage_a")
class PerceptionStageAPlanner(SystemTwo):
    uses_prompt = False
    runs_every_chunk = True

    @property
    def required_views(self) -> tuple[str, ...]:
        return SIDE_VIEWS

    @property
    def required_goal_views(self) -> tuple[str, ...]:
        return ()

    def _load(self, model: ModelLoadConfig) -> None:
        path = Path(model.model_path)
        missing = [file for file in WEIGHT_FILES if not (path / file).is_file()]
        if missing:
            raise FileNotFoundError(f"Stage A requires a local checkpoint in {path}; missing {', '.join(missing)}")
        calibration = Path(self.config.camera_calibration_path or DEFAULT_CALIBRATION)
        try:
            cameras = yaml.safe_load(calibration.read_text(encoding="utf-8"))["cameras"]
            self.cameras = {
                view: camera_from_xyaxes(cameras[view]["pos"], cameras[view]["xyaxes"], cameras[view]["fovy"])
                for view in SIDE_VIEWS
            }
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as err:
            raise ValueError(f"Invalid Stage A fixed-camera calibration: {calibration}") from err

        from ._stage_a.coarse import CoarseEstimator

        self.estimator = CoarseEstimator(path, device=model.device)
        self.reset()

    def reset(self) -> None:
        self._step_index = 0
        self._boxes: ImageBoxes = {}
        self._saw_gripper_close = False
        self._seated_frames = 0

    def _act(self, obs: dict[str, Any], prev_plan: PlanResult | None) -> PlanResult:
        instruction = obs["instruction"]
        steps = task_steps(obs.get("task_id", ""), instruction)
        if not steps:
            return PlanResult(actor_instruction=instruction)

        gripper_closed = obs["proprio"]["gripper"] < 0.5
        self._saw_gripper_close |= gripper_closed
        more_steps = self._step_index + 1 < len(steps)
        required_marks = {"place"} if self._seated_frames >= 2 else {"pick", "place"}
        have_marks = all(required_marks <= self._boxes.get(view, {}).keys() for view in SIDE_VIEWS)
        if more_steps or not have_marks:
            scene = self.estimator.predict(obs)
            part_id, seat_id = steps[self._step_index]
            if more_steps:
                seated = (not gripper_closed and self._saw_gripper_close
                          and looks_placed(scene, part_id, seat_id))
                self._seated_frames = self._seated_frames + 1 if seated else 0
                if self._seated_frames >= 2:
                    self._step_index += 1
                    self._boxes = {}
                    self._saw_gripper_close = False
                    self._seated_frames = 0
                    part_id, seat_id = steps[self._step_index]

            # Check the final target even on the frame that makes it active.
            if self._step_index == len(steps) - 1 and self._seated_frames < 2:
                seated = not gripper_closed and looks_placed(scene, part_id, seat_id)
                self._seated_frames = self._seated_frames + 1 if seated else 0

            part = detected_part(scene, part_id)
            can_mark_pick = not gripper_closed and self._seated_frames == 0
            pick = part_points(part_id, part) if part is not None and can_mark_pick else None
            place = place_points(seat_id, scene)
            for view in SIDE_VIEWS:
                view_boxes = self._boxes.setdefault(view, {})
                for role, points in (("pick", pick), ("place", place)):
                    if points is not None and role not in view_boxes:
                        box = projected_box(points, self.cameras[view], IMAGE_HW)
                        if box is not None:
                            view_boxes[role] = tuple(int(x) for x in np.rint(box))

        return PlanResult(
            actor_instruction=instruction,
            current_step_index=self._step_index,
            plan=[{"part": part, "seat": seat} for part, seat in steps],
            image_boxes={view: dict(boxes) for view, boxes in self._boxes.items() if boxes},
        )
