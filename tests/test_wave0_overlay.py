import json

import numpy as np
from PIL import Image

from scripts.record_wave0_overlay import EpisodeFrames, PART, VIEWS, draw_frame, markers, project


def test_part_predictions_project_only_onto_side_views():
    camera = (np.zeros(3), np.eye(3), 90)
    images = {view: Image.new("RGB", (640, 360)) for view in VIEWS}
    part = np.array([0, 0, -1])
    points = list(markers({
        "parts": {
            "bolt_m24x70": {"presence": 0.8, "centre": part},
            "nut_m30": {"presence": 0.1, "centre": np.array([0.2, 0, -1])},
        },
        "fixture": [0.4, 0.4, 0],
        "seats": {"tray": {"centre": np.array([0.2, 0.2, -1])}},
    }, -1))
    assert [kind for _, _, kind in points] == ["bolt m24x70", "fixture", "tray"]
    assert project(np.array([0, 0, 1]), camera, (640, 360)) is None
    result = draw_frame(images, points, {"left": camera, "right": camera}, "New attempt")
    assert result.width % 2 == result.height % 2 == 0
    x, y = project(part, camera, (640, 360))
    assert result.getpixel((x, y + 60)) == Image.new("RGB", (1, 1), PART).getpixel((0, 0))
    assert result.getpixel((x + 640, y + 60)) == result.getpixel((x, y + 60))
    assert result.crop((1280, 60, 1920, 420)).tobytes() == images["wrist"].tobytes()


def test_recording_keeps_synchronised_inputs_and_terminal_frame(tmp_path):
    frames = EpisodeFrames(tmp_path)
    observation = {"images": dict.fromkeys(VIEWS, "encoded"),
                   "proprio": {"joint_pos": [0, 1, 2, 3, 4, 5]}}
    frames.append({"observation": observation, "step": 0, "done": False})
    frames.append({"observation": observation, "step": 1, "done": False})
    frames.append({"observation": observation, "step": 2, "done": False})
    frames.append({"observation": observation, "step": 3, "done": True})
    captured = [json.loads(path.read_text()) for path in sorted(tmp_path.glob("*.json"))]
    assert [frame["step"] for frame in captured] == [0, 2, 3]
    assert all(frame["images"] == observation["images"] and frame["proprio"] == observation["proprio"]
               for frame in captured)
