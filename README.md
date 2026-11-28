# Reality Check Policy — π₀ Actor

Submission policy repository for the Reality Check Hackathon (`schema_version: 3`, offline judged runtime `ghcr.io/lucasucal/rc-policy:v13`).

- **Entry point:** `policy.dual_system:DualSystemSubmissionPolicy` (`manifest.json`)
- **Weights repo:** `https://huggingface.co/Sahana16/rc-qwen-pi0-weights` (mounted read-only at `/weights` with subfolders `/weights/qwen`, `/weights/pi0`, `/weights/paligemma_tokenizer`)

The submission disables the Qwen planner by default and passes the task instruction directly to π₀. The current weight snapshot uses the unfine-tuned π₀ base checkpoint.

## Self-test

```sh
python3 scripts/selftest.py --weights /path/to/rc-qwen-pi0-weights
```
