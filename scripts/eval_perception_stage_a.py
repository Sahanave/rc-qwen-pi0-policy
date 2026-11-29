"""Evaluate the published Stage A snapshot on public practice-sim reset frames."""

import argparse
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
VIEWS = ("left", "right")
PRESENCE = 0.5


def yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def part_rotation(kind, prediction, axis_frame):
    axis, tangent, across = axis_frame(prediction["axis"])
    if kind.startswith("bolt"):
        # The bolt's local +X points towards its head; spin is not predicted.
        direction = prediction["head"] - prediction["tip"]
        sign = -1 if axis @ direction < 0 else 1
        return np.column_stack((sign * axis, tangent, sign * across))
    if kind.startswith("nut"):
        phase = np.arctan2(*prediction["hex"]) / 6
        tangent = np.cos(phase) * tangent + np.sin(phase) * across
    return np.column_stack((tangent, np.cross(axis, tangent), axis))


def mesh_in_body(model, data, geom_name, body_position, body_rotation):
    geom = model.geom(geom_name).id
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    vertices = model.mesh_vert[start:start + count]
    geom_rotation = data.geom_xmat[geom].reshape(3, 3)
    return (vertices @ geom_rotation.T + data.geom_xpos[geom] - body_position) @ body_rotation


def projected_box(points, camera, image_hw):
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


def box_scores(truth, prediction):
    if prediction is None:
        return 0.0, None
    overlap = np.minimum(truth[2:], prediction[2:]) - np.maximum(truth[:2], prediction[:2])
    intersection = np.maximum(overlap, 0).prod()
    union = (truth[2:] - truth[:2]).prod() + (prediction[2:] - prediction[:2]).prod() - intersection
    centre_error = np.linalg.norm((truth[:2] + truth[2:] - prediction[:2] - prediction[2:]) / 2)
    return float(intersection / union), float(centre_error)


def object_geometry(env, prediction, fixture_spec, axis_frame):
    data, model = env.data, env.model
    base_z = data.xpos[model.body("base_link").id, 2]
    fixture_id = model.body("fixture").id
    position, rotation = data.xpos[fixture_id], data.xmat[fixture_id].reshape(3, 3)
    px, py, yaw = prediction["fixture"]
    pred_rotation = yaw_rotation(yaw)
    fixture_mesh = mesh_in_body(model, data, "fixture_body_visual", position, rotation)
    yield "fixture", position, np.array([px, py, 0]), fixture_mesh, rotation, pred_rotation, None

    tray = env.seats["tray"]
    spec = fixture_spec["tray"]
    # The tray is part of one print: bound its low floor and walls up to the block face.
    half_x = tray.half[0]
    wall = spec["wall"] / 1000
    tray_points = np.array(list(itertools.product(
        (-half_x - wall, half_x), (-tray.half[1] - wall, tray.half[1] + wall),
        (-tray.floor_z, tray.top_z - tray.floor_z),
    )))
    yield ("tray", np.array([*tray.xy, tray.floor_z]),
           prediction["seats"]["tray"]["centre"] + [0, 0, base_z],
           tray_points, rotation, pred_rotation, None)

    supported = prediction["parts"]
    for part in (*env.task.parts, *(p for p in env.clutter_pool if p.name in env.active_clutter)):
        kind = part.part.part_id
        if kind not in supported:
            continue
        pred_part = supported[kind]
        position, rotation = env.part_pose(part.name)
        vertices = mesh_in_body(model, data, f"{part.body}_visual", position, rotation)
        endpoint_mm = None
        if kind.startswith("bolt"):
            truth = env.bolt_points(part.name)
            endpoint_mm = max(np.linalg.norm(pred_part[k] + [0, 0, base_z] - truth[k])
                              for k in ("head", "tip")) * 1000
        yield (kind, position, pred_part["centre"] + [0, 0, base_z], vertices, rotation,
               part_rotation(kind, pred_part, axis_frame), endpoint_mm)


def measure_frame(env, prediction, images, cell, fixture_spec, axis_frame):
    rows, boxes = [], {name: [] for name in VIEWS}
    nominal_cameras = {}
    for name, (pos, axes, fovy) in cell.side_cameras().items():
        x, y = np.asarray(axes, dtype=float).reshape(2, 3)
        x /= np.linalg.norm(x)
        y -= (x @ y) * x
        y /= np.linalg.norm(y)
        nominal_cameras[name] = (pos, np.column_stack((x, y, np.cross(x, y))), fovy)
    parts = prediction["parts"]
    seen = set()
    for kind, pos, estimated, mesh, rot, estimated_rot, endpoint_mm in object_geometry(
        env, prediction, fixture_spec, axis_frame
    ):
        if kind in seen:
            raise ValueError(f"Multiple {kind} instances: Stage A outputs only one pose per type")
        seen.add(kind)
        detected = kind not in parts or parts[kind]["presence"] >= PRESENCE
        row = dict(object=kind, detected=detected, centre_mm=float(np.linalg.norm(estimated - pos) * 1000),
                   views={})
        if endpoint_mm is not None:
            row["endpoint_mm"] = float(endpoint_mm)
        for name in VIEWS:
            idx = env.model.camera(name).id
            actual = (env.data.cam_xpos[idx], env.data.cam_xmat[idx].reshape(3, 3), env.model.cam_fovy[idx])
            shape = images[name].shape[:2]
            truth = projected_box(mesh @ rot.T + pos, actual, shape)
            if truth is None:
                continue
            points = mesh @ estimated_rot.T + estimated
            exact = projected_box(points, actual, shape) if detected else None
            nominal = projected_box(points, nominal_cameras[name], shape) if detected else None
            row["views"][name] = dict(exact=box_scores(truth, exact), nominal=box_scores(truth, nominal))
            boxes[name].append((kind, truth, nominal))
        rows.append(row)
    false_positives = [kind for kind, part in parts.items() if kind not in seen and part["presence"] >= PRESENCE]
    return rows, boxes, false_positives


def overlay(images, boxes, path):
    from PIL import Image, ImageDraw

    width = images[VIEWS[0]].shape[1]
    height = images[VIEWS[0]].shape[0]
    canvas = Image.new("RGB", (2 * width, height + 24))
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(VIEWS):
        offset = i * width
        canvas.paste(Image.fromarray(images[name]), (offset, 24))
        draw.text((offset + 8, 5), f"{name}   Green: simulation truth | Orange: Stage A (nominal camera)",
                  fill="white")
        for kind, truth, prediction in boxes[name]:
            for box, colour in ((truth, "#43ef82"), (prediction, "#ffb14c")):
                if box is not None:
                    rectangle = tuple(np.rint(box + [offset, 24, offset, 24]).astype(int))
                    draw.rectangle(rectangle, outline=colour, width=2)
            x, y = truth[:2]
            draw.text((offset + x, max(24, 24 + y - 13)), kind, fill="white", stroke_width=2, stroke_fill="black")
    canvas.save(path)


def percentiles(values):
    return "/".join(f"{value:.2f}" for value in np.percentile(values, [50, 90])) if values else "n/a"


def report(episodes):
    rows = [row for ep in episodes for row in ep["objects"]]
    tp = sum(row["detected"] for row in rows if row["object"] not in ("fixture", "tray"))
    parts = sum(row["object"] not in ("fixture", "tray") for row in rows)
    fp = sum(len(ep["false_positives"]) for ep in episodes)
    print(f"{len(episodes)} episodes | {tp}/{parts} part detections | {fp} false positives | "
          f"inference median/p90 ms {percentiles([ep['inference_ms'] for ep in episodes])}")
    for kind in sorted({row["object"] for row in rows}):
        selected = [row for row in rows if row["object"] == kind]
        errors = [row["centre_mm"] for row in selected]
        success = [sum(row["detected"] and row["centre_mm"] <= limit for row in selected) / len(selected)
                   for limit in (10, 20)]
        endpoints = [row["endpoint_mm"] for row in selected if "endpoint_mm" in row]
        print(f"{kind} n={len(selected)}: centre mm {percentiles(errors)}, "
              f"detected within 10/20 mm {success[0]:.0%}/{success[1]:.0%}"
              + (f", worst bolt endpoint mm {percentiles(endpoints)}" if endpoints else ""))
        for view in VIEWS:
            for camera in ("exact", "nominal"):
                scores = [row["views"][view][camera] for row in selected if view in row["views"]]
                if not scores:
                    print(f"  {view} {camera}: no in-frame truth")
                    continue
                iou = np.median([score[0] for score in scores])
                centres = [score[1] for score in scores if score[1] is not None]
                print(f"  {view} {camera} (n={len(scores)}): IoU {iou:.3f}, centre px {percentiles(centres)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="Local model snapshot root")
    parser.add_argument("--engine", required=True, type=Path, help="Practice bundle's engine directory")
    parser.add_argument("--out", required=True, type=Path, help="Directory for metrics.json and overlays")
    parser.add_argument("--seed-start", default=1000, type=int)
    parser.add_argument("--seeds", default=16, type=int, help="Number of consecutive seeds per task")
    args = parser.parse_args()
    if args.seed_start < 0 or args.seeds < 1:
        parser.error("--seed-start must be nonnegative and --seeds must be positive")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path[:0] = [str(args.engine.resolve()), str(args.snapshot.resolve())]
    from perception.coarse import CoarseEstimator
    from perception.geometry import axis_frame
    from rc_engine import cell
    from rc_engine.schema import encode_policy_images
    from rc_engine.tasks.fixture import FIXTURE_SPEC
    from rc_engine.tasks.tabletop import TabletopEnv

    predictor = CoarseEstimator(args.snapshot / "perception", device="cpu")
    if predictor.refiner is None:
        parser.error("snapshot must include the enabled Stage A crop refiner")
    args.out.mkdir(parents=True, exist_ok=True)
    episodes = []
    for task in TASKS:
        env = TabletopEnv(task)
        try:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                raw = env.reset(seed, options={"profile": "public"})
                encoded = encode_policy_images(raw.images, jpeg_quality=90)
                obs = dict(images={name: encoded[name] for name in VIEWS},
                           proprio={"joint_pos": raw.joint_pos})
                start = perf_counter()
                prediction = predictor.predict(obs)
                elapsed = (perf_counter() - start) * 1000
                rows, boxes, fp = measure_frame(
                    env, prediction, raw.images, cell, env.task.fixture_spec or FIXTURE_SPEC, axis_frame,
                )
                if seed == args.seed_start or (task == TASKS[0] and seed == args.seed_start + 1):
                    overlay(raw.images, boxes, args.out / f"{task}-{seed}.png")
                episodes.append(dict(task=task, seed=seed, inference_ms=elapsed, objects=rows, false_positives=fp))
        finally:
            env.close()
    (args.out / "metrics.json").write_text(json.dumps(episodes, indent=2) + "\n")
    report(episodes)


if __name__ == "__main__":
    main()
