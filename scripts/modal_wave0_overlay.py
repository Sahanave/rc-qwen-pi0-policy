"""Re-record Wave 0 practice episodes with the Stage A perception overlay."""

import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import modal


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path(os.environ.get("RC_HACKATHON_REPO", ROOT.parent / "Reality-Check-Hackathon"))
PRACTICE = BUNDLE / "reality-check-practice"
STAGE_A = Path(os.environ.get("RC_STAGE_A_SNAPSHOT", ROOT.parent / "wave0_videos/stage-a"))
RELEASE = json.loads((PRACTICE / "runtime/release.json").read_text())["image"]
POLICY_IMAGE = f"{RELEASE['repository']}@{RELEASE['platform_digests']['linux/amd64']}"
POLICY_REF = "ea83254a260b6f667bda4de1f72d2c8bf9b26ded"
WEIGHTS_REF = "97465a46c4b8b699ae35cfec0b4a9899b76f50ab"
STAGE_A_REF = "0c73d104e956c3a27e38657f96a67686fcc50d0a"
TASK = "bolt_to_tray"
SEED = 2
RESULTS = "rc-judging-rehearsal-runs"
CASES = {
    "k8_nfe3-industrial_bay": (8, 1, None),
    "k8_nfe3-real_cell": (8, 1, "real_cell"),
    "k16_nfe3-real_cell": (16, 1, "real_cell"),
    "k8_nfe3_bestof4-real_cell": (8, 4, "real_cell"),
}
BASE = Path("/opt/rehearsal")

app = modal.App("rc-wave0-stage-a-overlay")
results = modal.Volume.from_name(RESULTS)
weights = modal.Volume.from_name("rc-hackathon-data")
image = (
    modal.Image.from_registry(POLICY_IMAGE).entrypoint([])
    .apt_install("ffmpeg", "libegl1", "libgl1", "libgl1-mesa-dri", "libosmesa6")
    .run_commands(
        "python -m venv /opt/rehearsal-venv",
        "/opt/rehearsal-venv/bin/pip install mujoco==4.0.1 numpy==2.4.6 pillow==13.0.0 httpx==0.28.1 psutil==7.2.2 pyyaml",
    )
    .add_local_dir(PRACTICE / "engine/rc_engine", str(BASE / "engine/rc_engine"))
    .add_local_dir(PRACTICE / "runner/rc_runner", str(BASE / "runner/rc_runner"))
    .add_local_dir(PRACTICE / "checks/rc_checks/rc_checks", str(BASE / "runner/rc_checks"))
    .add_local_dir(PRACTICE / "practice", str(BASE / "runner/practice"))
    .add_local_file(PRACTICE / "runtime/release.json", str(BASE / "release.json"))
    .add_local_file(BUNDLE / "training-ideas/scripts/run_judging_rehearsal.py", str(BASE / "rehearsal.py"))
    .add_local_file(ROOT / "scripts/record_wave0_overlay.py", str(BASE / "record_wave0_overlay.py"))
    .add_local_dir(STAGE_A / "perception", "/opt/stage-a/perception")
)


@app.function(
    image=image, gpu=["L40S", "A100-80GB", "H100"], cpu=8, memory=49152,
    timeout=3600, max_containers=1, serialized=True, block_network=True, restrict_modal_access=True,
    volumes={
        "/weights": weights.with_mount_options(
            sub_path=f"/judging-rehearsal/weights/{WEIGHTS_REF}", read_only=True,
        ),
        "/recordings": results,
    },
)
def record(archive, engine_ref, run_id, cases):
    submission = Path("/submission")
    submission.mkdir(exist_ok=True)
    subprocess.run(["tar", "-x", "-C", str(submission)], input=archive, check=True)
    py = "/opt/rehearsal-venv/bin/python"
    summaries = []
    for name in cases:
        chunk, samples, room = CASES[name]
        output = Path("/recordings/wave0") / run_id / name
        output.mkdir(parents=True)
        metadata = dict(task=TASK, seed=SEED, git_sha=POLICY_REF, engine_sha=engine_ref, hf_sha=WEIGHTS_REF,
                        perception_sha=STAGE_A_REF, recording="new_attempt",
                        projection="nominal_camera", renderer="osmesa", room_option=room, chunk_size=chunk,
                        num_denoising_steps=3, num_action_samples=samples, planner_disabled=True)
        code = """
import json
import sys
from pathlib import Path

import yaml
import rehearsal
from record_wave0_overlay import EpisodeFrames

sys.path.insert(0, "/opt/rehearsal/runner")
from rc_checks import load_release
from rc_runner.launch import finalize_submission_tree
from practice.checks_run import run_checks

output, raw = sys.argv[1:]
metadata = json.loads(raw)
submission = Path("/submission")
config_path = submission / "configs/pipeline.yaml"
config = yaml.safe_load(config_path.read_text())
for key in ("chunk_size", "num_denoising_steps", "num_action_samples"):
    config["actor"][key] = metadata[key]
config_path.write_text(yaml.safe_dump(config))
checks = run_checks(submission, Path("/weights"), load_release(Path("/opt/rehearsal/release.json")))
for line in checks.lines():
    print(line, flush=True)
if not checks.ok:
    raise RuntimeError("Practice checks rejected the submission or weights")
finalize_submission_tree(submission)
rehearsal.EpisodeFrames = EpisodeFrames
rehearsal.run(Path(output), [metadata["seed"]], metadata, disable_planner=True, tasks=(metadata["task"],),
              room=metadata["room_option"], renderer=metadata["renderer"], act_timeout=10, weights_subdir="pi05")
"""
        try:
            subprocess.run([py, "-c", code, str(output), json.dumps(metadata)], cwd=BASE, check=True)
        finally:
            results.commit()
        row = json.loads((output / "report.json").read_text())["episodes"][0]
        if row["room"] != name.split("-", 1)[1]:
            raise RuntimeError(f"Expected {name}, engine showed {row['room']!r}")
        summaries.append(row)
    return summaries


@app.local_entrypoint()
def main(cases: str = "", run_id: str = ""):
    names = cases.split(",") if cases else list(CASES)[:2]
    if len(names) != len(set(names)) or any(name not in CASES for name in names):
        raise ValueError(f"Choose distinct recording cases from {', '.join(CASES)}")
    run_id = run_id or f"stage-a-overlays-{uuid4().hex[:8]}"
    if not run_id.replace("-", "").isalnum():
        raise ValueError("Run ID must contain only letters, digits and hyphens")
    engine_ref = subprocess.check_output(["git", "-C", str(BUNDLE), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(BUNDLE), "status", "--porcelain"]):
        raise ValueError("Recording requires a clean practice bundle")
    archive = subprocess.check_output(["git", "-C", str(ROOT), "archive", "--format=tar", POLICY_REF])
    print(f"New attempts → {RESULTS}:/wave0/{run_id}", flush=True)
    for result in record.remote(archive, engine_ref, run_id, names):
        print(json.dumps(result), flush=True)
