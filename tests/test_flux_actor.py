import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from inference.actors import flux
from inference.config import load_config
from inference.interfaces import ACTOR_REGISTRY, HOME_Q
from policy import dual_system

FLUX_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pipeline-flux.yaml"


def test_flux_actor_uses_local_bf16_checkpoint_and_eight_absolute_actions(tmp_path, monkeypatch):
    cfg = load_config(FLUX_CONFIG)
    cfg.actor.device = "cpu"
    assert cfg.planner.disabled
    assert cfg.actor.chunk_size == 8 and cfg.actor.num_denoising_steps == 3
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setattr(dual_system, "load_config", lambda: cfg)
    monkeypatch.setattr(dual_system, "DualSystemPolicy", lambda *, config: SimpleNamespace(load=lambda: None))
    dual_system.DualSystemSubmissionPolicy().load()
    assert Path(cfg.actor.model_path) == tmp_path / "flux"
    path = Path(cfg.actor.model_path)
    path.mkdir()
    for filename in ("model.safetensors", "video_vae.safetensors"):
        (path / filename).touch()
    (path / "text_encoder").mkdir()
    stats = {"q01": [-1] * 7, "q99": [1] * 7}
    export = {"torch_dtype": "bfloat16", "action_dim": 7, "chunk_size": 16, "fps": 20,
              "action_parameterization": "absolute", "gripper_flip_dims": [],
              "camera_keys": ["images.wrist", "images.left", "images.right"],
              "state_normalization": stats, "action_normalization": stats}
    (path / "config.json").write_text(json.dumps(export))

    calls = []
    model_cfg = SimpleNamespace(num_inference_steps=4, chunk_size=16)
    model = SimpleNamespace(config=model_cfg, prepare_inference=lambda **kwargs: kwargs == {"compile": False},
                            reset=lambda: None)
    monkeypatch.setitem(sys.modules, "flux_action.models.text_encoder", SimpleNamespace(load_text_encoder=str))
    monkeypatch.setitem(sys.modules, "flux_action.models.video_vae", SimpleNamespace(load_video_vae=str))

    def restore(directory, **kwargs):
        calls.append((directory, kwargs))
        return model

    monkeypatch.setitem(sys.modules, "flux_action.policy", SimpleNamespace(
        FluxActionPolicy=SimpleNamespace(from_pretrained=restore),
    ))

    class Tensor(np.ndarray):
        def permute(self, *axes):
            return self.transpose(axes)

        def to(self, _device):
            return self

        def float(self):
            return self

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        from_numpy=lambda value: value.view(Tensor), tensor=lambda value, **kwargs: np.asarray(value),
        inference_mode=nullcontext, isfinite=np.isfinite, float32=np.float32,
    ))
    monkeypatch.setattr(flux, "decode_jpeg_pil", lambda value: np.full((2, 3, 3), value, dtype=np.uint8))
    predicted = np.tile([*HOME_Q, 0.5], (1, 16, 1)).view(Tensor)
    predicted[0, 0, 0] += 0.5

    def predict(batch):
        assert list(batch["state"][0]) == [*HOME_Q, 0.25]
        assert batch["task"] == ["move"]
        for view, feature in cfg.actor.camera_keys.items():
            assert (batch[feature] == images[view]).all()
        return predicted

    model.predict_action_chunk = predict
    actor = ACTOR_REGISTRY["flux_action"](cfg.actor)
    actor.load()
    assert calls == [(path, {"device": "cpu", "video_vae": str(path / "video_vae.safetensors"),
                             "text_encoder": str(path / "text_encoder")})]
    assert model.config.chunk_size == 16 and model.config.num_inference_steps == 3
    images = {"left": 1, "right": 2, "wrist": 3}
    obs = {"images": images, "proprio": {"joint_pos": HOME_Q, "gripper": 0.25}}
    result = actor.act(obs, "move")
    assert result.raw_actions == predicted[0, :8].tolist()
    assert result.actions[0]["values"][0] == pytest.approx(0.05)
    actor.reset()
    with pytest.warns(DeprecationWarning, match="use act"):
        assert actor.predict_chunk(obs, "move") == result

    export["state_normalization"] = {}
    (path / "config.json").write_text(json.dumps(export))
    with pytest.raises(ValueError, match="seven finite q01/q99"):
        actor.load()
