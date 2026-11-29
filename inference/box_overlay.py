"""Project base-frame geometry and mark observations for the actor."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

import numpy as np
from PIL import ImageDraw

from .interfaces import ImageBoxes, decode_jpeg_pil

Camera = tuple[np.ndarray, np.ndarray, float]
SIDE_VIEWS = ("left", "right")


def yaw_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def camera_from_xyaxes(position: Any, axes: Any, fovy: float) -> Camera:
    position = np.asarray(position, dtype=float)
    x, y = np.array(axes, dtype=float).reshape(2, 3)
    if position.shape != (3,) or not np.isfinite([position, x, y]).all() or not 0 < fovy < 180:
        raise ValueError("invalid fixed-camera position, axes or vertical field of view")
    if np.linalg.norm(x) == 0 or np.linalg.norm(np.cross(x, y)) == 0:
        raise ValueError("fixed-camera x and y axes must be nonzero and independent")
    x /= np.linalg.norm(x)
    y -= (x @ y) * x
    y /= np.linalg.norm(y)
    return position, np.column_stack((x, y, np.cross(x, y))), fovy


def projected_box(points: np.ndarray, camera: Camera, image_hw: tuple[int, int]) -> np.ndarray | None:
    position, rotation, fovy = camera
    height, width = image_hw
    camera_points = (points - position) @ rotation
    depth = -camera_points[:, 2]
    if not np.isfinite(camera_points).all() or (depth <= 0).any():
        return None
    focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
    pixels = camera_points[:, :2] * [focal, -focal] / depth[:, None]
    pixels += [(width - 1) / 2, (height - 1) / 2]
    lo = np.maximum(pixels.min(axis=0), [0, 0])
    hi = np.minimum(pixels.max(axis=0), [width - 1, height - 1])
    return np.r_[lo, hi] if (hi > lo).all() else None


def with_box_overlays(obs: dict[str, Any], boxes: ImageBoxes) -> dict[str, Any]:
    if not boxes:
        return obs
    images = dict(obs["images"])
    for view in SIDE_VIEWS:
        if not (view_boxes := boxes.get(view)):
            continue
        image = decode_jpeg_pil(images[view])
        draw = ImageDraw.Draw(image)
        for role, colour, label, ink in (("pick", "lime", "1", "black"), ("place", "blue", "2", "white")):
            if role not in view_boxes:
                continue
            box = view_boxes[role]
            draw.rectangle(box, outline=colour, width=2)
            x, y = box[:2]
            label_y = max(0, y - 13)
            draw.rectangle((x, label_y, x + 11, label_y + 12), fill=colour)
            draw.text((x + 2, label_y), label, fill=ink)
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=95, subsampling=0)
            images[view] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {**obs, "images": images}
