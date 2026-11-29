"""Record three practice cameras and add Stage A predictions after the rollout."""

import base64
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


VIEWS = ("left", "right", "wrist")
PART = "#ffbd54"
FIXTURE = "#68dcff"
SEAT = "#aefe8e"
FRAME_STRIDE = 2
PREDICTION_STRIDE = 4


class EpisodeFrames:
    def __init__(self, directory):
        self.directory = directory
        self.count = 0

    def append(self, response):
        if response["step"] % FRAME_STRIDE and not response["done"]:
            return
        obs = response["observation"]
        frame = {"step": response["step"], "images": obs["images"],
                 "proprio": {"joint_pos": obs["proprio"]["joint_pos"]}}
        (self.directory / f"{self.count:06d}.json").write_text(json.dumps(frame))
        self.count += 1

    def encode(self, output, fps):
        subprocess.run(
            ["/opt/venv/bin/python", __file__, str(self.directory), str(output), str(fps / FRAME_STRIDE)],
            check=True,
        )


def nominal_cameras(cell):
    cameras = {}
    for view in VIEWS[:2]:
        camera = cell["cameras"][view]
        x, y = np.asarray(camera["xyaxes"], dtype=float).reshape(2, 3)
        x /= np.linalg.norm(x)
        y -= (x @ y) * x
        y /= np.linalg.norm(y)
        cameras[view] = (np.asarray(camera["pos"]), np.column_stack((x, y, np.cross(x, y))),
                         camera["fovy"])
    return cameras


def project(point, camera, size):
    position, axes, fovy = camera
    x, y, z = (point - position) @ axes
    if not np.isfinite([x, y, z]).all() or z >= 0:
        return None
    width, height = size
    scale = height / (-2 * z * np.tan(np.deg2rad(fovy) / 2))
    u, v = (width - 1) / 2 + x * scale, (height - 1) / 2 - y * scale
    if 0 <= u < width and 0 <= v < height:
        return round(u), round(v)
    return None


def markers(prediction, table_z):
    for part, pose in prediction["parts"].items():
        if pose["presence"] >= 0.5:
            yield pose["centre"], PART, part.replace("_", " ")
    yield np.r_[prediction["fixture"][:2], table_z], FIXTURE, "fixture"
    for seat, pose in prediction["seats"].items():
        yield pose["centre"], SEAT, "tray" if seat == "tray" else ""


def draw_heading(width, label):
    heading = Image.new("RGB", (width, 60), "#151c25")
    draw = ImageDraw.Draw(heading)
    title = ImageFont.load_default(size=18)
    text = ImageFont.load_default(size=15)
    draw.text((12, 6), label, fill="white", font=title)
    for x, word, color in ((12, "Part", PART), (100, "Fixture", FIXTURE), (200, "Seat / tray", SEAT)):
        draw.ellipse((x, 36, x + 8, 44), fill=color)
        draw.text((x + 14, 31), word, fill=color, font=text)
    draw.text((335, 31), "Stage A predictions | nominal camera projection (approximate)", fill="white",
              font=text)
    return heading


def draw_frame(images, points, cameras, label):
    width, height = images["left"].size
    heading = draw_heading(width * 3, label)
    top = heading.height
    canvas = Image.new("RGB", (width * 3, height + top + 26), "#151c25")
    canvas.paste(heading)
    draw = ImageDraw.Draw(canvas)
    text = ImageFont.load_default(size=15)
    for i, view in enumerate(VIEWS):
        image = images[view]
        if view in cameras:
            side = ImageDraw.Draw(image)
            for point, color, name in points:
                pixel = project(point, cameras[view], image.size)
                if pixel is None:
                    continue
                u, v = pixel
                side.ellipse((u - 5, v - 5, u + 5, v + 5), fill=color, outline="#151c25", width=1)
                if name:
                    x = min(u + 8, max(0, width - 4 - text.getlength(name)))
                    side.text((x, max(0, v - 15)), name, fill=color, font=text,
                              stroke_width=2, stroke_fill="#151c25")
        canvas.paste(image, (i * width, top))
        draw.text((i * width + 12, top + height + 4), view.capitalize(), fill="white", font=text)
    return canvas


def encode(directory, output, fps):
    sys.path.insert(0, "/opt/stage-a")
    import torch
    from perception.coarse import CoarseEstimator

    torch.set_num_threads(4)
    estimator = CoarseEstimator(Path("/opt/stage-a/perception"), device="cpu")
    if estimator.refiner is None:
        raise RuntimeError("Stage A checkpoint must include the enabled crop refiner")
    cell = json.loads(Path("/opt/rehearsal/engine/rc_engine/assets/cell/cell.json").read_text())
    cameras = nominal_cameras(cell)
    label = f"Wave 0 pi0.5 + Stage A overlay   |   {output.parent.name.replace('-', ' / ')}"
    points = None
    for index, frame_path in enumerate(sorted(directory.glob("*.json"))):
        frame = json.loads(frame_path.read_text())
        if points is None or frame["step"] % PREDICTION_STRIDE == 0:
            points = list(markers(estimator.predict(frame), cell["table_z_in_base"]))
        images = {view: Image.open(BytesIO(base64.b64decode(frame["images"][view]))).convert("RGB")
                  for view in VIEWS}
        draw_frame(images, points, cameras, label).save(directory / f"{index:06d}.jpg", quality=90)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-framerate", str(fps),
         "-i", str(directory / "%06d.jpg"), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(output)],
        check=True,
    )


if __name__ == "__main__":
    encode(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
