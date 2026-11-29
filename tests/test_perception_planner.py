import base64
import os
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from inference.config import load_config
from inference.interfaces import HOME_Q, decode_jpeg_pil
from inference.pipeline import DualSystemPolicy
from inference.planners.perception import SIDE_VIEWS, WEIGHT_FILES, looks_placed, part_points, task_steps
from inference.validation import InputValidationError


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pipeline-pi05-perception.yaml"
FIXTURE = "bolt_and_nut_to_fixture"
TRAY = "bolt_to_tray"


def jpeg(colour):
    with BytesIO() as buf:
        Image.new("RGB", (640, 360), colour).save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def observation(step, *, episode="e1", gripper=1.0, task=FIXTURE,
                instruction="Insert the smaller bolt, then seat the nut.", colour="white"):
    image = jpeg(colour)
    return {
        "schema_version": 3, "episode_id": episode, "step": step, "task_id": task,
        "instruction": instruction, "proprio": {"joint_pos": list(HOME_Q), "gripper": gripper},
        "images": {"left": image, "right": image, "wrist": jpeg("teal")},
    }


def prediction(*, seated=False, missing=False, moved=False):
    return {
        "parts": {
            "bolt_m16x50": {
                "head": np.array([0.36, 0.20, 0.012] if seated else [0.20 if moved else 0.12, -0.18, 0.015]),
                "tip": np.array([0.36, 0.20, -0.040] if seated else [0.25 if moved else 0.17, -0.18, 0.015]),
                "presence": 0.1 if missing else 0.9,
            },
            "nut_m30": {"centre": np.array([0.32, -0.19, 0.02]), "axis": np.array([0, 0, 1]), "presence": 0.9},
            "washer_m33": {"centre": np.array([-0.18, -0.21, 0.02]), "axis": np.array([0, 0, 1]), "presence": 0.9},
        },
        "seats": {
            "bore_m16": {"centre": np.array([0.36, 0.20, 0.0])},
            "hex_m30": {"centre": np.array([0.58, 0.17, 0.0])},
            "tray": {"centre": np.array([-0.22, 0.15, 0.0])},
        },
        "fixture": (0.36, 0.20, 0.0),
    }


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    cfg = load_config(CONFIG)
    cfg.base_dir = tmp_path
    cfg.planner.prompt_file = "not-present.txt"
    cfg.planner.camera_calibration_path = "camera.yaml"
    cfg.planner.device = cfg.actor.device = "cpu"
    cfg.planner.model_path = str(tmp_path)
    cfg.actor.type, cfg.actor.action_format = "mock", "delta"
    (tmp_path / "camera.yaml").write_text(
        "cameras:\n" + "".join(
            f"  {view}: {{pos: [0, 0, 1], xyaxes: [1, 0, 0, 0, 1, 0], fovy: 90}}\n"
            for view in SIDE_VIEWS
        ),
        encoding="utf-8",
    )
    for file in WEIGHT_FILES:
        (tmp_path / file).touch()

    stub = SimpleNamespace(scene=prediction(), raw=[])

    def predict(obs):
        stub.raw.append(obs)
        return stub.scene

    def load(path, *, device):
        assert path == tmp_path and device == "cpu"
        assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
        return SimpleNamespace(predict=predict)

    monkeypatch.setitem(sys.modules, "inference.planners._stage_a.coarse", SimpleNamespace(CoarseEstimator=load))
    policy = DualSystemPolicy(cfg)
    captured = []
    real_predict_rows = policy.actor._predict_rows

    def capture(obs, instruction):
        captured.append((obs, instruction))
        return real_predict_rows(obs, instruction)

    monkeypatch.setattr(policy.actor, "_predict_rows", capture)
    return policy, stub, captured


def test_actor_receives_labelled_side_frames_without_mutating_the_observation(pipeline):
    policy, stub, captured = pipeline
    policy.load()
    first = observation(0)
    result = policy.act(first)
    assert result["type"] == "action_chunk" and result["chunk_len"] == 8
    assert policy.act(first) is result and len(captured) == 1
    annotated, instruction = captured[0]
    assert instruction == first["instruction"]
    assert annotated["images"]["wrist"] == first["images"]["wrist"]
    assert annotated["proprio"] is first["proprio"]
    assert stub.raw[0] is first and first["images"]["left"] == jpeg("white")
    first_plan = policy._last_plan
    for view in SIDE_VIEWS:
        image = decode_jpeg_pil(annotated["images"][view])
        assert image.size == (640, 360)
        for role, channel in (("pick", 1), ("place", 2)):
            x0, y0, x1, _ = first_plan.image_boxes[view][role]
            rgb = image.getpixel(((x0 + x1) // 2, y0))
            assert rgb[channel] > 220 and sum(rgb) - rgb[channel] < 80

    stub.scene = prediction(moved=True)
    policy.act(observation(8, colour="black"))
    assert policy._last_plan.image_boxes == first_plan.image_boxes
    updated = decode_jpeg_pil(captured[-1][0]["images"]["left"])
    assert updated.getpixel((0, 0)) == (0, 0, 0)


def test_fixture_switch_requires_release_and_persistent_seat_evidence(pipeline):
    policy, stub, _ = pipeline
    policy.load()
    policy.act(observation(0))
    original = policy._last_plan.image_boxes
    policy.act(observation(8, gripper=0.1))
    policy.act(observation(16))
    assert policy._last_plan.image_boxes == original

    stub.scene = prediction(seated=True)
    policy.act(observation(24))
    assert policy._last_plan.current_step_index == 0
    policy.act(observation(32))
    plan = policy._last_plan
    assert plan.current_step_index == 1
    assert plan.plan == [{"part": "bolt_m16x50", "seat": "bore_m16"}, {"part": "nut_m30", "seat": "hex_m30"}]
    assert all(plan.image_boxes[v][role] != original[v][role] for v in SIDE_VIEWS for role in ("pick", "place"))

    stub.scene = prediction(missing=True)
    policy.act(observation(0, episode="e2"))
    assert policy._last_plan.current_step_index == 0
    assert all(set(boxes) == {"place"} for boxes in policy._last_plan.image_boxes.values())


def test_tray_marks_freeze_and_unsupported_tasks_pass_through(pipeline):
    policy, stub, captured = pipeline
    policy.load()
    args = dict(task=TRAY, instruction="Move the washer to the tray.")
    policy.act(observation(0, **args))
    assert policy._last_plan.plan == [{"part": "washer_m33", "seat": "tray"}]
    boxes = policy._last_plan.image_boxes
    policy.act(observation(8, gripper=0.2, **args))
    assert len(stub.raw) == 1 and policy._last_plan.image_boxes == boxes

    unknown = observation(0, episode="e2", task="1", instruction="Move the bolt to the tray.")
    policy.act(unknown)
    assert captured[-1] == (unknown, unknown["instruction"])
    assert len(stub.raw) == 1


def test_missing_pick_marks_recover_after_an_unsuccessful_grip(pipeline):
    policy, stub, _ = pipeline
    policy.load()
    stub.scene = prediction(missing=True)
    policy.act(observation(0))
    initial = policy._last_plan.image_boxes
    assert all(set(initial[view]) == {"place"} for view in SIDE_VIEWS)

    stub.scene = prediction(moved=True)
    policy.act(observation(8, gripper=0.1))
    assert policy._last_plan.image_boxes == initial
    policy.act(observation(16))
    plan = policy._last_plan
    assert plan.current_step_index == 0
    assert all("pick" in plan.image_boxes[view] for view in SIDE_VIEWS)
    assert all(plan.image_boxes[view]["place"] == initial[view]["place"] for view in SIDE_VIEWS)


def test_late_washer_detection_in_the_tray_does_not_create_pick_marks(pipeline):
    policy, stub, _ = pipeline
    policy.load()
    args = dict(task=TRAY, instruction="Move the washer to the tray.")
    washer = stub.scene["parts"]["washer_m33"]
    washer["presence"] = 0.1
    policy.act(observation(0, **args))
    policy.act(observation(8, gripper=0.1, **args))

    washer["presence"] = 0.9
    washer["centre"] = stub.scene["seats"]["tray"]["centre"] + [0, 0, 0.0025]
    policy.act(observation(16, **args))
    assert all(set(policy._last_plan.image_boxes[view]) == {"place"} for view in SIDE_VIEWS)
    policy.act(observation(24, **args))

    washer["centre"] += [0.3, 0, 0]
    policy.act(observation(32, **args))
    assert len(stub.raw) == 4
    assert all(set(policy._last_plan.image_boxes[view]) == {"place"} for view in SIDE_VIEWS)


def test_late_nut_detection_in_the_final_fixture_seat_does_not_create_pick_marks(pipeline):
    policy, stub, _ = pipeline
    policy.load()
    policy.act(observation(0))
    policy.act(observation(8, gripper=0.1))

    stub.scene = prediction(seated=True)
    nut = stub.scene["parts"]["nut_m30"]
    nut["presence"] = 0.1
    policy.act(observation(16))
    policy.act(observation(24))
    assert policy._last_plan.current_step_index == 1
    policy.act(observation(32, gripper=0.1))

    nut["presence"] = 0.9
    nut["centre"] = stub.scene["seats"]["hex_m30"]["centre"] + [0, 0, -0.0002]
    policy.act(observation(40))
    assert all(set(policy._last_plan.image_boxes[view]) == {"place"} for view in SIDE_VIEWS)


def test_both_bolt_ends_must_be_in_the_rotated_tray():
    scene = prediction()
    x, y, z = scene["seats"]["tray"]["centre"]
    scene["fixture"] = (0, 0, np.pi / 2)
    bolt = {
        "head": [x + 0.05, y, z + 0.027],
        "tip": [x - 0.0595, y, z + 0.027],
        "presence": 0.9,
    }
    scene["parts"]["bolt_m30x100"] = bolt
    assert looks_placed(scene, "bolt_m30x100", "tray")
    bolt["tip"][0] = x - 0.125
    assert not looks_placed(scene, "bolt_m30x100", "tray")


def test_switching_to_an_already_seated_nut_does_not_mark_it_for_pickup(pipeline):
    policy, stub, _ = pipeline
    policy.load()
    policy.act(observation(0))
    policy.act(observation(8, gripper=0.1))

    stub.scene = prediction(seated=True)
    stub.scene["parts"]["nut_m30"]["centre"] = stub.scene["seats"]["hex_m30"]["centre"] + [0, 0, -0.0002]
    policy.act(observation(16))
    policy.act(observation(24))
    assert policy._last_plan.current_step_index == 1
    assert all(set(policy._last_plan.image_boxes[view]) == {"place"} for view in SIDE_VIEWS)


def test_nut_first_holds_step_until_the_nut_is_below_the_chamfer(pipeline):
    policy, stub, _ = pipeline
    policy.load()
    args = dict(instruction="Seat the nut in its hex pocket, then insert the smaller bolt.")
    policy.act(observation(0, **args))
    original = policy._last_plan.image_boxes
    policy.act(observation(8, gripper=0.1, **args))

    mouth = stub.scene["seats"]["hex_m30"]["centre"]
    nut = stub.scene["parts"]["nut_m30"]
    nut["centre"] = mouth + [0.0, 0.0, 0.0128 - 0.004]
    policy.act(observation(16, **args))
    policy.act(observation(24, **args))
    assert policy._last_plan.current_step_index == 0
    assert policy._last_plan.image_boxes == original

    nut["centre"] = mouth + [0.0, 0.0, 0.0128 - 0.013]
    policy.act(observation(32, **args))
    assert policy._last_plan.current_step_index == 0
    policy.act(observation(40, **args))
    assert policy._last_plan.current_step_index == 1


@pytest.mark.parametrize(("instruction", "expected"), [
    ("Seat the nut in its hex pocket and the smaller bolt in its hole.", ("nut_m30", "hex_m30")),
    ("Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket.",
     ("bolt_m16x50", "bore_m16")),
])
def test_fixture_order_follows_the_named_part(instruction, expected):
    assert task_steps(FIXTURE, instruction)[0] == expected


def test_missing_wrist_validation(pipeline):
    policy, _, _ = pipeline
    policy.load()
    obs = observation(0)
    del obs["images"]["wrist"]
    with pytest.raises(InputValidationError, match="wrist"):
        policy.act(obs)


@pytest.mark.parametrize(("part_id", "half_head"), [("bolt_m16x50", 0.005), ("bolt_m30x100", 0.0095)])
def test_bolt_pick_geometry_includes_the_full_head(part_id, half_head):
    head = np.array([0.16, -0.12, 0.025])
    axis = np.array([0.6, 0.8, 0.0])
    tip = head - 0.05 * axis
    axial_offsets = (part_points(part_id, {"head": head, "tip": tip}) - head) @ axis
    assert np.unique(np.round(axial_offsets, 5)) == pytest.approx([-0.05, -half_head, half_head])


def test_missing_snapshot_is_reported_before_importing_the_model(pipeline, tmp_path):
    policy, _, _ = pipeline
    (tmp_path / "side-crop.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="side-crop.safetensors"):
        policy.load()
