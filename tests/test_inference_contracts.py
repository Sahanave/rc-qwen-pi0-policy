import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from inference.actors import pi05
from inference.config import ActorConfig, PipelineConfig, PlannerConfig, load_config
from inference.interfaces import ACTOR_REGISTRY, HOME_Q, PLANNER_REGISTRY, PlanResult, SystemOne, SystemTwo
from inference.pipeline import build_planner
from inference.planners import qwen_vl
from policy import dual_system

PI05_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pipeline-pi05.yaml"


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
        type="pi05",
        chunk_size=16,
        use_relative_actions=fault == "relative",
        image_features=dict.fromkeys(camera_keys.values()) if fault != "camera" else {"wrong": None},
        input_features={"observation.state": SimpleNamespace(shape=(7,))},
        output_features={"action": SimpleNamespace(shape=(6 if fault == "action" else 7,))},
    )

    def checkpoint(path, *, local_files_only):
        assert path == actor.config.model_path and local_files_only
        assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
        return cfg

    def instance(config):
        assert config.device == "cpu"
        if actor.config.type in ("lerobot_pi0", "lerobot_pi05"):
            assert config.dtype == "float32"
        loaded = SimpleNamespace(config=config, reset=lambda: None)
        loaded.to = lambda **kwargs: loaded
        loaded.eval = lambda: loaded
        return loaded

    def policy(path, *, config, strict, local_files_only):
        assert path == actor.config.model_path and strict and local_files_only
        return instance(config)

    def load_model(loaded, path, *, strict):
        assert loaded.config is cfg and strict
        assert path == Path(actor.config.model_path) / "model.safetensors"
        if fault == "weights":
            raise RuntimeError("Missing key in strict load")

    def processor(registry, feature, missing=False):
        quantiles = actor.config.type == "lerobot_pi05" and fault != "quantiles"
        lower, upper = ("q01", "q99") if quantiles else ("mean", "std")
        state = {} if missing else {f"{feature}.{lower}": Stat([0] * 7), f"{feature}.{upper}": Stat([1] * 7)}
        return SimpleNamespace(steps=[SimpleNamespace(_registry_name=registry, state_dict=lambda: state)])

    def processors(config, *, pretrained_path, preprocessor_overrides):
        assert pretrained_path == actor.config.model_path and config is cfg
        assert preprocessor_overrides["device_processor"]["device"] == "cpu"
        if actor.config.type == "lerobot_pi05":
            assert preprocessor_overrides["tokenizer_processor"]["tokenizer_name"] == str(
                Path(pretrained_path) / "tokenizer"
            )
        return (
            processor("normalizer_processor", "observation.state", missing=fault == "stats"),
            processor("unnormalizer_processor", "action"),
        )

    for name, values in {
        "torch": {"float32": "float32"},
        "lerobot.configs.policies": {"PreTrainedConfig": SimpleNamespace(from_pretrained=checkpoint)},
        "lerobot.policies.factory": {"make_pre_post_processors": processors},
        "lerobot.policies.pi0.modeling_pi0": {"PI0Policy": SimpleNamespace(from_pretrained=policy)},
        "lerobot.policies.pi05.modeling_pi05": {"PI05Policy": instance},
        "lerobot.policies.smolvla.modeling_smolvla": {"SmolVLAPolicy": SimpleNamespace(from_pretrained=policy)},
        "safetensors.torch": {"load_model": load_model},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**values))


@pytest.mark.parametrize("kind", sorted(ACTOR_REGISTRY))
def test_registered_actor_load_act_and_legacy_alias(kind, tmp_path, monkeypatch):
    cfg = ActorConfig(type=kind, model_path=str(tmp_path), device="cpu",
                      dtype="bfloat16" if kind in ("lerobot_pi0", "lerobot_pi05") else "float32",
                      chunk_size=2, max_joint_delta=0.1)
    if kind == "lerobot_pi05":
        cfg.camera_keys = load_config(PI05_CONFIG).actor.camera_keys
        (tmp_path / "tokenizer").mkdir()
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


@pytest.mark.parametrize("fault, error, diagnostic", [
    ("relative", ValueError, "absolute joint targets"),
    ("quantiles", ValueError, "normalization statistics"),
    ("tokenizer", FileNotFoundError, "local tokenizer"),
    ("weights", RuntimeError, "Missing key in strict load"),
])
def test_pi05_rejects_invalid_checkpoint(fault, error, diagnostic, tmp_path, monkeypatch):
    cfg = load_config(PI05_CONFIG).actor
    cfg.model_path, cfg.device = str(tmp_path), "cpu"
    actor = ACTOR_REGISTRY["lerobot_pi05"](cfg)
    (tmp_path / "model.safetensors").touch()
    if fault != "tokenizer":
        (tmp_path / "tokenizer").mkdir()
    stub_lerobot(monkeypatch, actor, fault)
    with pytest.raises(error, match=diagnostic):
        actor.load()


@pytest.mark.parametrize(("config", "actor_type", "folder", "planner_folder", "disabled"), [
    (None, "lerobot_pi0", "pi0", "qwen", True),
    (PI05_CONFIG, "lerobot_pi05", "pi05", "qwen", True),
    (PI05_CONFIG.with_name("pipeline-pi05-perception.yaml"), "lerobot_pi05", "pi05", "perception", False),
])
def test_submission_selects_the_matching_snapshot_folder(config, actor_type, folder, planner_folder, disabled,
                                                         tmp_path, monkeypatch):
    cfg = load_config(config)
    assert cfg.actor.type == actor_type and cfg.planner.disabled is disabled
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setattr(dual_system, "load_config", lambda: cfg)
    monkeypatch.setattr(dual_system, "DualSystemPolicy", lambda *, config: SimpleNamespace(load=lambda: None))
    dual_system.DualSystemSubmissionPolicy().load()
    assert cfg.actor.model_path == str(tmp_path / folder)
    assert cfg.planner.model_path == str(tmp_path / planner_folder)


def test_pi05_applies_opt_in_inference_settings(tmp_path, monkeypatch):
    cfg = load_config(PI05_CONFIG).actor
    assert cfg.chunk_size == 8
    assert cfg.num_denoising_steps == 3

    cfg.model_path, cfg.device = str(tmp_path), "cpu"
    actor = ACTOR_REGISTRY["lerobot_pi05"](cfg)
    (tmp_path / "model.safetensors").touch()
    (tmp_path / "tokenizer").mkdir()
    stub_lerobot(monkeypatch, actor)
    actor.load()
    assert actor.policy.config.num_inference_steps == 3
    assert actor.policy.config.chunk_size == 16

    class ActionTensor(np.ndarray):
        def detach(self):
            return self

        def to(self, **kwargs):
            return self

    predicted = np.array([[[*HOME_Q, i / 16] for i in range(16)]]).view(ActionTensor)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        Tensor=ActionTensor, tensor=np.array, float32=np.float32, inference_mode=nullcontext,
    ))
    monkeypatch.setattr(pi05, "validate_actor_inputs", lambda *args, **kwargs: {})
    actor.preprocess = actor.postprocess = lambda value: value
    actor.policy.predict_action_chunk = lambda batch: predicted

    result = actor.act({"proprio": {"joint_pos": HOME_Q, "gripper": 0.0}}, "move")
    assert result.raw_actions == predicted[0, :8].tolist()
    assert len(result.actions) == 8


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
    if kind == "perception_stage_a":
        monkeypatch.setattr(planner, "_load", lambda model: None)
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


def test_pi05_allows_explicitly_omitted_camera_key(tmp_path, monkeypatch):
    cfg = load_config(PI05_CONFIG).actor
    cfg.model_path, cfg.device = str(tmp_path), "cpu"
    cfg.camera_keys = {
        "left": "observation.images.base_0_rgb",
        "wrist": "observation.images.left_wrist_0_rgb",
    }
    cfg.omitted_camera_keys = ("observation.images.right_wrist_0_rgb",)
    actor = ACTOR_REGISTRY["lerobot_pi05"](cfg)
    (tmp_path / "model.safetensors").touch()
    (tmp_path / "tokenizer").mkdir()
    stub_lerobot(monkeypatch, actor)
    # Restore all 3 checkpoint features on the stubbed config so omission is exercised.
    orig_from_pretrained = sys.modules["lerobot.configs.policies"].PreTrainedConfig.from_pretrained

    def three_cam_checkpoint(path, *, local_files_only):
        c = orig_from_pretrained(path, local_files_only=local_files_only)
        c.image_features = {
            "observation.images.base_0_rgb": None,
            "observation.images.left_wrist_0_rgb": None,
            "observation.images.right_wrist_0_rgb": None,
        }
        return c

    sys.modules["lerobot.configs.policies"].PreTrainedConfig.from_pretrained = three_cam_checkpoint
    actor.load()

    bad = ActorConfig(
        type="lerobot_pi05",
        model_path=str(tmp_path),
        device="cpu",
        camera_keys=dict(cfg.camera_keys),
        omitted_camera_keys=("observation.images.unknown",),
    )
    with pytest.raises(ValueError, match="camera_keys"):
        ACTOR_REGISTRY["lerobot_pi05"](bad).load()


def test_pi05_medoid_selection_picks_consensus_chunk():
    from inference.actors.pi05 import _select_medoid_chunk

    outlier = [[10.0] * 7] * 4
    cluster_a = [[-0.01] * 7] * 4
    cluster_center = [[0.0] * 7] * 4
    cluster_b = [[0.01] * 7] * 4
    cluster_c = [[0.0] * 7] * 4
    chosen = _select_medoid_chunk([outlier, cluster_a, cluster_center, cluster_b, cluster_c])
    assert chosen == cluster_center


def test_actor_config_rejects_invalid_denoising_and_samples():
    with pytest.raises(ValueError, match="num_denoising_steps"):
        ActorConfig(num_denoising_steps=0)
    with pytest.raises(ValueError, match="num_denoising_steps"):
        ActorConfig(num_denoising_steps=3.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_action_samples"):
        ActorConfig(num_action_samples=0)
    with pytest.raises(ValueError, match="num_action_samples"):
        ActorConfig(num_action_samples=4.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_action_samples"):
        ActorConfig(num_action_samples=True)
