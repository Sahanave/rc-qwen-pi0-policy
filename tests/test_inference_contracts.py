import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from inference.config import ActorConfig, PipelineConfig, PlannerConfig
from inference.interfaces import ACTOR_REGISTRY, HOME_Q, PLANNER_REGISTRY, PlanResult, SystemOne, SystemTwo
from inference.pipeline import build_planner
from inference.planners import qwen_vl


class Stat:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self.value


def stub_lerobot(monkeypatch, actor, fault=None):
    camera_keys = actor.config.camera_keys
    cfg = SimpleNamespace(
        dtype="float32",
        image_features=dict.fromkeys(camera_keys.values()) if fault != "camera" else {"wrong": None},
        input_features={"observation.state": SimpleNamespace(shape=(7,))},
        output_features={"action": SimpleNamespace(shape=(6 if fault == "action" else 7,))},
    )

    def checkpoint(path, *, local_files_only):
        assert path == actor.config.model_path and local_files_only
        assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
        return cfg

    def policy(path, *, config, strict, local_files_only):
        assert path == actor.config.model_path and strict and local_files_only
        assert config.device == "cpu"
        if actor.config.type == "lerobot_pi0":
            assert config.dtype == "float32"
        loaded = SimpleNamespace(config=config, reset=lambda: None)
        loaded.to = lambda **kwargs: loaded
        loaded.eval = lambda: loaded
        return loaded

    def processor(registry, feature, missing=False):
        state = {} if missing else {f"{feature}.mean": Stat([0] * 7), f"{feature}.std": Stat([1] * 7)}
        return SimpleNamespace(steps=[SimpleNamespace(_registry_name=registry, state_dict=lambda: state)])

    def processors(config, *, pretrained_path, preprocessor_overrides):
        assert pretrained_path == actor.config.model_path and config is cfg
        assert preprocessor_overrides["device_processor"]["device"] == "cpu"
        return (
            processor("normalizer_processor", "observation.state", missing=fault == "stats"),
            processor("unnormalizer_processor", "action"),
        )

    for name, values in {
        "torch": {"float32": "float32"},
        "lerobot.configs.policies": {"PreTrainedConfig": SimpleNamespace(from_pretrained=checkpoint)},
        "lerobot.policies.factory": {"make_pre_post_processors": processors},
        "lerobot.policies.pi0.modeling_pi0": {"PI0Policy": SimpleNamespace(from_pretrained=policy)},
        "lerobot.policies.smolvla.modeling_smolvla": {"SmolVLAPolicy": SimpleNamespace(from_pretrained=policy)},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**values))


@pytest.mark.parametrize("kind", sorted(ACTOR_REGISTRY))
def test_registered_actor_load_act_and_legacy_alias(kind, tmp_path, monkeypatch):
    cfg = ActorConfig(type=kind, model_path=str(tmp_path), device="cpu", dtype="bfloat16" if kind == "lerobot_pi0" else "float32",
                      chunk_size=2, max_joint_delta=0.1)
    actor = ACTOR_REGISTRY[kind](cfg)
    obs = {"proprio": {"joint_pos": HOME_Q, "gripper": 0.7}}
    if kind != "mock":
        (tmp_path / "model.safetensors").touch()
        stub_lerobot(monkeypatch, actor)
        monkeypatch.setattr(actor, "_predict_rows", lambda obs, instruction: [
            [*(joint + 1.0 for joint in HOME_Q), 1.5] for _ in range(2)
        ])
    with pytest.raises(RuntimeError, match="load"):
        actor.act(obs, "move")
    actor.load()
    first = actor.act(obs, "move")
    assert len(first.actions) == len(first.raw_actions) == cfg.chunk_size
    for row in first.actions:
        assert row["type"] == "joint_delta" and len(row["values"]) == 6
        assert max(map(abs, row["values"])) <= 0.05
        assert 0.0 <= row["gripper"] <= 1.0
    if kind != "mock":
        assert first.clamped_joints > 0
    actor.reset()
    with pytest.warns(DeprecationWarning, match="use act"):
        assert actor.predict_chunk(obs, "move") == first


@pytest.mark.parametrize("fault, diagnostic", [
    ("camera", "camera_keys"), ("action", "dimension of 7"), ("stats", "normalization statistics"),
])
def test_actor_rejects_invalid_checkpoint(fault, diagnostic, tmp_path, monkeypatch):
    actor = ACTOR_REGISTRY["lerobot_pi0"](ActorConfig(model_path=str(tmp_path), device="cpu"))
    (tmp_path / "model.safetensors").touch()
    stub_lerobot(monkeypatch, actor, fault)
    with pytest.raises(ValueError, match=diagnostic):
        actor.load()
    with pytest.raises(RuntimeError, match="load"):
        actor.act({}, "move")


def test_actor_subclasses_cannot_replace_act():
    with pytest.raises(TypeError, match="not override"):
        class UnsafeActor(SystemOne):
            def act(self, obs, instruction):
                return None


@pytest.mark.parametrize("kind", sorted(PLANNER_REGISTRY))
def test_registered_planner_contract(kind, monkeypatch):
    planner = build_planner(PipelineConfig(
        planner=PlannerConfig(type=kind, device="cpu", model_path="/local", system_prompt="prompt"),
    ))
    assert type(planner) is PLANNER_REGISTRY[kind]
    assert isinstance(planner, SystemTwo)
    with pytest.raises(RuntimeError, match="load"):
        planner.act({"instruction": "move"})
    if kind == "qwen_vl":
        class Batch(dict):
            def to(self, device):
                assert device == "cpu"
                return self

        def format_prompt(messages, **kwargs):
            assert "Task instruction: move" in messages[-1]["content"][-1]["text"]
            return "formatted prompt"

        class Processor:
            apply_chat_template = staticmethod(format_prompt)
            batch_decode = staticmethod(lambda *args, **kwargs: ['{"actor_instruction":"pick up the bolt"}'])

            def __call__(self, *, text, **kwargs):
                assert text == ["formatted prompt"]
                return Batch(input_ids=np.array([[1, 2]]))

        def local_loader(path, *, local_files_only, **kwargs):
            assert path == "/local"
            assert local_files_only
            model = SimpleNamespace(eval=lambda: None, generate=lambda **kwargs: np.array([[1, 2, 3]]))
            model.to = lambda device: model
            return model

        stub = SimpleNamespace(from_pretrained=local_loader)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="float32", inference_mode=nullcontext))
        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
            AutoModelForImageTextToText=stub,
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: Processor()),
        ))
        monkeypatch.setattr(qwen_vl, "validate_planner_inputs", lambda *a, **kw: {})
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    planner.load()
    assert os.environ["HF_HUB_OFFLINE"] == "0"
    observation = {"instruction": "move"}
    plan = planner.act(observation)
    assert isinstance(plan, PlanResult)
    assert plan.actor_instruction == ("pick up the bolt" if kind == "qwen_vl" else "move")
    assert planner.plan(observation, None) == plan
