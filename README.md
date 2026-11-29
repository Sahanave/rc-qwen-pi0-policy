# Reality Check Policy — π₀ and π₀.₅ Actors

Submission policy repository for the Reality Check Hackathon (`schema_version: 3`, offline judged runtime `ghcr.io/lucasucal/rc-policy:v13`).

- **Entry point:** `policy.dual_system:DualSystemSubmissionPolicy` (`manifest.json`)
- **Weights repo:** `https://huggingface.co/Sahana16/rc-qwen-pi0-weights` (mounted read-only at `/weights` with subfolders `pi05/`, `pi0/`, `qwen/` and `paligemma_tokenizer/` in the π₀.₅ snapshot)

The submission disables the Qwen planner by default and passes the task instruction directly to the actor.
This repository contains the full inference pipeline; the judged runtime mounts the separate weights snapshot.

- **SystemOne** (`inference/interfaces.py`) loads the actor and converts raw model rows to schema-v3 joint deltas with UR12e joint and tool speed limits. Both LeRobot actors use the checkpoint's precision and an explicit left/right/wrist camera map.
- **SystemTwo** (`inference/interfaces.py`) is the optional planner: Qwen supplies an instruction, or Stage A marks the actor's side-camera images.

## Choosing the actor

| Actor | `actor.type` in `configs/pipeline.yaml` | Weights folder | Hugging Face revision |
| --- | --- | --- | --- |
| π₀ (default; Submission 1) | `lerobot_pi0` | `pi0/` | `56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5` |
| π₀.₅ step 2,000 (opt-in) | `lerobot_pi05` | `pi05/` | `08c0ab1ea8151d30c0045a68b1b7b3c88f6a9bca` |

For local π₀.₅ testing, set `RC_PIPELINE_CONFIG="$PWD/configs/pipeline-pi05.yaml"` before invoking self-test
or starting the policy. For a judged submission, copy [the opt-in config](configs/pipeline-pi05.yaml) to
`configs/pipeline.yaml` in a new commit and pin that GitHub ref with the matching model revision.
The wrapper chooses the folder from the actor type; changing only the Hugging Face revision does not switch models.
π₀.₅ is a SystemOne actor; both default configs still disable SystemTwo.
For the original π₀ code and weights pairing, use the exact [Submission 1 refs](#submission-1--fine-tuned-π-actor-only).

## Adding a new SystemOne (actor) or SystemTwo (planner)

Both base classes live in [`inference/interfaces.py`](inference/interfaces.py). The pipeline calls their
public `load() -> None` methods offline; implement the hooks rather than replacing `load()` or `act()`.
The `ModelLoadConfig` passed to `_load(model)` provides the local model path, resolved device and configured
dtype. Keep model-dependent imports inside the implementation so an unused model need not be installed or loaded.

| Role | Implement | Public interface |
| --- | --- | --- |
| **SystemOne** | Add a subclass in `inference/actors/`. Implement `_load(model) -> None` and `_predict_rows(obs, instruction) -> list[list[float]]`. Use `validate()` for checkpoint-specific checks and `reset()` for model state, calling `super().reset()` to reset the tracker. See [π₀](inference/actors/pi0.py) and [the LeRobot base](inference/actors/lerobot.py). | `act(obs, instruction: str) -> ActorResult` converts rows to schema-v3 actions. Each row has six joint values followed by an absolute gripper target in `[0, 1]`. Return 1 to `chunk_size` rows (at most 16). The base class tracks the speed-limited arm target and clamps the deltas; do not convert to the wire format in the model hook. |
| **SystemTwo** | Add a subclass in `inference/planners/`. Implement `_load(model) -> None` for a model-backed planner and `_act(obs, prev_plan) -> PlanResult`. `prev_plan` is `None` on the first call. See [Qwen](inference/planners/qwen_vl.py) and [Noop](inference/planners/noop.py). | `act(obs, prev_plan: PlanResult \| None = None) -> PlanResult` supplies `actor_instruction` to SystemOne. Keep the task instruction usable as a fallback if the model cannot produce a plan. |

1. Register the class with `@register_actor("your_actor")` or `@register_planner("your_planner")`.
   Import the new module in the matching package's `__init__.py` so the decorator runs. Select the registry
   key under `actor.type` or `planner.type` in [`configs/pipeline.yaml`](configs/pipeline.yaml).
   Set `planner.disabled: false` when testing a new planner; the submission default stays actor-only.
2. For an actor, set `actor.action_format: absolute` for absolute arm joint positions or `delta` for
   joint increments, both in radians. Replace the legacy `action_mode` field if changing the format.
   Map observation views explicitly in `actor.camera_keys`: keys are `left`, `right` and `wrist`; values
   are the checkpoint's image features. Map each expected feature exactly once. Do not guess by ordering.
   Use the precision the checkpoint and runtime support: **π₀ and π₀.₅ preserve their checkpoint dtype**
   (rather than using the actor YAML dtype). Other implementations should choose and
   validate their own precision explicitly.
3. Keep the [manifest entry point](manifest.json) intact. The wrapper uses `$RC_WEIGHTS_DIR/pi05`
   for `lerobot_pi05`, `$RC_WEIGHTS_DIR/pi0` otherwise, and `$RC_WEIGHTS_DIR/qwen` or
   `$RC_WEIGHTS_DIR/perception` for the selected planner, regardless of YAML `model_path`.
   A replacement can use the existing role folder in a new snapshot or deliberately update
   [the wrapper](policy/dual_system.py) if it needs a different layout.
4. Add contract coverage using local or stubbed model loads. Run the tests and self-test; expect
   `ALL PASS`, not `CONTRACT ONLY`. Then run judged practice from the
   [participant bundle](https://github.com/Ice-Citron/Reality-Check-Hackathon/blob/sahana-branch/reality-check-practice/contestants/PRACTICE.md)
   with your committed repo and pinned weights.

```sh
# In this repository, with pytest and the inference dependencies installed:
PYTHONPATH=rc_sdk python3 -m pytest -q tests
python3 scripts/selftest.py --weights /path/to/downloaded-model-snapshot

# In the participant bundle root, after starting the public engine per PRACTICE.md:
runner/.venv/bin/python -m practice run --repo /path/to/rc-qwen-pi0-policy \
  --model https://huggingface.co/Sahana16/rc-qwen-pi0-weights \
  --revision 56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5 \
  --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-3 --judged
```

Before submitting, check that the stock manifest loads offline, the camera mapping matches the exported model,
the actions are finite and within robot limits, and both tasks finish without runtime errors or budget
timeouts. Inspect the scores and videos separately: a successful run does not mean the robot solved the task.
Substitute the new weights revision in the practice command when testing a new export.

## Testing Stage A as a box source

Stage A estimates part and fixture poses from the left and right images and six joint angles.
This standalone CPU-only, no-training
check does not change the policy or test how well π₀.₅ acts on the boxes.

Use Python 3.11–3.13 with the simulator's pinned dependencies
(`reality-check-practice/engine/pyproject.toml`) plus compatible versions of
PyTorch, torchvision, timm, opencv-python-headless, and safetensors. Obtain the full
[Stage A snapshot](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/tree/95866cf0fd8c6adef40241ecb778b946db4736fe)
at that revision, including its Python code and both weight files. Run from this repository:

```sh
OMP_NUM_THREADS=4 python scripts/eval_perception_stage_a.py \
  --engine /path/to/Reality-Check-Hackathon/reality-check-practice/engine \
  --snapshot /path/to/stage-a-snapshot --out /path/to/perception-eval-out
```

The script renders one reset frame from each public task for seeds 1000–1015 by default
(`--seed-start`, `--seeds` change the range). It writes per-frame metrics and up to three
left/right overlays. Position numbers include all present supported classes; the share within
10/20 mm also requires presence ≥ 0.5 for parts. The fixture metric is XY at a fixed table height,
and the tray metric is its floor centre. Boxes are clipped geometry projections, not visible-pixel
annotations. Simulator-truth boxes use the true camera for each episode. Predicted boxes use either
that same camera (diagnostic only) or the published nominal cell calibration (no episode truth).
Misses score zero IoU and are excluded from box-centre error.

## Opt in to the Stage A planner

Use `RC_PIPELINE_CONFIG="$PWD/configs/pipeline-pi05-perception.yaml"` for local testing, or copy
[the config](configs/pipeline-pi05-perception.yaml) to `configs/pipeline.yaml` for judging.
It selects `planner.type: perception_stage_a` and keeps the π₀.₅ settings from the actor-only config.
No Qwen weights or goal images are needed by this planner.

Copy `perception/`'s two JSON files and two safetensors from the pinned
[Stage A snapshot](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/tree/95866cf0fd8c6adef40241ecb778b946db4736fe)
into the **same weights snapshot** as `pi05/`. Preserve the model's MIT copyright notice and
torchvision notice with those assets. The inference source and notices are vendored from
that revision under [`inference/planners/_stage_a/`](inference/planners/_stage_a/). Nothing downloads
at inference time; use Python 3.11 or newer locally with compatible PyTorch, torchvision, timm,
OpenCV and safetensors.

The actor gets the original instruction and proprioception, with green **1** around the pick
and blue **2** around the tray or active fixture seat. Marks are fixed on the left and right
views for each part; the wrist is untouched. Missing detections can leave a box blank.
On the two-part public fixture task, the planner switches targets after a grip/release cycle
and two chunk observations consistent with seating the first part. This is a heuristic, not a
simulator success signal. Unsupported tasks receive the original, unmarked observation.

Projection defaults to the [provisional practice calibration](configs/perception-cameras.yaml).
Side-camera jitter and real-cell calibration differences can move the boxes off target. To
override it, set `planner.camera_calibration_path` to an absolute file path or a path relative to
the repository root (to the config directory for a standalone config). Match the example's
`cameras.left/right` fields and use camera positions in UR `base_link` with vertical FOV in degrees.
This changes the box projection, not Stage A's bundled crop-refiner calibration.

## Hugging Face weights expectations

Use one **public, ungated** model repo, pinned to the full commit SHA for the actor selected above.
The runner mounts its snapshot read-only at `/weights` (`RC_WEIGHTS_DIR`) with directories preserved.
Files must be readable, and directories traversable, by UID/GID **10001:10001**. There is no network access
or guaranteed cache at inference time. Load by local path; write only to `/scratch`.

| Folder | What it must contain |
| --- | --- |
| `pi05/` | Native LeRobot π₀.₅ `config.json`, `model.safetensors`, both processor JSON recipes, their processor-step safetensors, and the local `tokenizer/` artifacts. The checkpoint uses seven-value observation/action features, absolute arm targets, and finite `q01`/`q99` statistics for state normalization and action inverse-normalization. |
| `pi0/` | LeRobot `config.json`, `model.safetensors`, `policy_preprocessor.json` and `policy_postprocessor.json`, plus every referenced artifact. The current export includes `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json` and the processor-step safetensors. Save finite, non-empty normalization statistics for `observation.state` and inverse-normalization statistics for `action` from training. This adapter validates 6 or 7 state values and 7 action values. |
| `qwen/` | Required when SystemTwo uses Qwen: Transformers model config and all safetensor shards and their index, image processor and tokenizer configs, tokenizer vocabulary/assets, and the chat template used by the model. Qwen is not loaded in the default actor-only configuration. |
| `perception/` | Required for the opt-in Stage A planner: `stage-a.json`, `stage-a.safetensors`, `side-crop.json`, and `side-crop.safetensors`, plus the upstream notices. |
| `paligemma_tokenizer/` and others | The current snapshot also ships the shared PaliGemma tokenizer; π₀ checks for `paligemma_tokenizer/` beside or inside its folder. Include any other tokenizer, base model, adapter or model assets the selected implementation loads, in their own directories. None may reference assets that have to be fetched at inference time. |

Keep published snapshots within the [100 GiB limit](https://github.com/Ice-Citron/Reality-Check-Hackathon/blob/sahana-branch/reality-check-practice/contestants/SUBMIT.md#your-model). Ship the model files directly, not archives or native binaries, and never put weights in GitHub.
Redistribute only models whose licences permit public ungated hosting, including any unchanged base models and
tokenizers; include original licence and attribution files. Keep the pinned revision accessible until judging
ends. A newer branch head is not a substitute for the exact validated SHA.

## Submission 1 — fine-tuned π₀, actor-only

The runtime self-test and one-input v13 smoke passed on the submission code below. The multi-room practice
run is a separate check; see its results before treating the policy as task-validated.

| Form field | Value |
| --- | --- |
| GitHub repository | `https://github.com/Sahanave/rc-qwen-pi0-policy` |
| Ref (validated inference code) | `2f2c98f9784af6d0b72e33a6ca554e46c81c6949` |
| Hugging Face model | `https://huggingface.co/Sahana16/rc-qwen-pi0-weights` |
| Model revision | `56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5` |

To run the self-test alone:

```sh
python3 scripts/selftest.py --weights /path/to/rc-qwen-pi0-weights
```
