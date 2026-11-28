# Reality Check Policy — π₀ Actor

Submission policy repository for the Reality Check Hackathon (`schema_version: 3`, offline judged runtime `ghcr.io/lucasucal/rc-policy:v13`).

- **Entry point:** `policy.dual_system:DualSystemSubmissionPolicy` (`manifest.json`)
- **Weights repo:** `https://huggingface.co/Sahana16/rc-qwen-pi0-weights` (mounted read-only at `/weights` with subfolders `/weights/qwen`, `/weights/pi0`, `/weights/paligemma_tokenizer`)

The submission disables the Qwen planner by default and passes the task instruction directly to π₀.
Use the [fine-tuned snapshot `56f6d870`](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/tree/56f6d87016b380b3bbe654bb7c3e4521f1cf9fe5).
This repository contains the full inference pipeline; the judged runtime mounts the separate weights snapshot.

- **SystemOne** (`inference/interfaces.py`) loads the actor and converts raw model rows to schema-v3 joint deltas with UR12e joint and tool speed limits. π₀ uses the checkpoint's precision and an explicit left/right/wrist camera map.
- **SystemTwo** (`inference/interfaces.py`) is the optional planner; Qwen loads from the local snapshot and its `act()` returns the instruction for SystemOne.

To swap models, register a new implementation and select it in `configs/pipeline.yaml`. This branch supports the fine-tuned π₀ weights; it does not include or validate a π₀.₅ checkpoint.

## Self-test

```sh
python3 scripts/selftest.py --weights /path/to/rc-qwen-pi0-weights
```
