"""Per-model vLLM venv (#132): one model moves to a newer vLLM, the rest do not."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from atr_serving import manager
from atr_serving.config import REPO_ROOT, Settings
from atr_serving.registry import ModelSpec, load_registry


def _spec(**kw) -> ModelSpec:
    base = {"id": "m", "engine": "vllm", "hf_repo": "org/m"}
    return ModelSpec(**{**base, **kw})


def test_default_is_the_settings_vllm():
    settings = Settings()
    assert manager.vllm_executable(_spec(), settings) == settings.vllm_python


def test_named_venv_is_used(tmp_path, monkeypatch):
    exe = tmp_path / ".venvs" / "vllm-next" / "bin" / "vllm"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setattr(manager, "REPO_ROOT", tmp_path)
    assert manager.vllm_executable(_spec(vllm_venv="vllm-next"), Settings()) == exe


def test_missing_venv_names_itself_and_the_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "REPO_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match=r"\.venvs/vllm-next.*make_venvs\.sh vllm-next"):
        manager.vllm_executable(_spec(vllm_venv="vllm-next"), Settings())


@pytest.mark.parametrize("bad", ["../vllm", "a/b", "..", ".", "", "x y"])
def test_venv_name_cannot_leave_venvs(bad):
    with pytest.raises(ValidationError):
        _spec(vllm_venv=bad)


def test_venv_only_for_vllm_models():
    with pytest.raises(ValidationError, match="only meaningful for engine vllm"):
        ModelSpec(id="t", engine="trocr", hf_repo="org/t", vllm_venv="vllm-next")


def test_launcher_puts_the_models_vllm_in_the_command(tmp_path, monkeypatch):
    exe = tmp_path / ".venvs" / "vllm-next" / "bin" / "vllm"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setattr(manager, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(manager, "gpu_budget",
                        lambda spec, gpu, settings: manager.Budget(0.5, "test"))
    monkeypatch.setattr(manager, "resolve_model_path", lambda spec, settings: "/merged/m")
    launched = []

    class FakeProc:
        pass

    monkeypatch.setattr(manager.subprocess, "Popen",
                        lambda cmd, **kw: launched.append(cmd) or FakeProc())
    manager.VllmLauncher().start(_spec(vllm_venv="vllm-next", max_num_seqs=64), 8210, 1,
                                 Settings())
    cmd = launched[0]
    assert cmd[:3] == [str(exe), "serve", "/merged/m"]
    assert cmd[cmd.index("--max-num-seqs") + 1] == "64"


def test_no_max_num_seqs_leaves_vllms_default(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "gpu_budget",
                        lambda spec, gpu, settings: manager.Budget(0.5, "test"))
    monkeypatch.setattr(manager, "resolve_model_path", lambda spec, settings: "/merged/m")
    launched = []
    monkeypatch.setattr(manager.subprocess, "Popen",
                        lambda cmd, **kw: launched.append(cmd) or object())
    manager.VllmLauncher().start(_spec(), 8210, 1, Settings())
    assert "--max-num-seqs" not in launched[0]


def test_vllm_env_puts_its_venv_first_on_path(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    env = manager.vllm_env(Path("/r/.venvs/vllm-next/bin/vllm"), 1)
    assert env["PATH"].split(":")[0] == "/r/.venvs/vllm-next/bin"
    assert env["PATH"].endswith("/usr/bin:/bin")
    assert env["CUDA_VISIBLE_DEVICES"] == "1"


def test_launcher_passes_that_env(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "gpu_budget",
                        lambda spec, gpu, settings: manager.Budget(0.5, "test"))
    monkeypatch.setattr(manager, "resolve_model_path", lambda spec, settings: "/merged/m")
    envs = []
    monkeypatch.setattr(manager.subprocess, "Popen",
                        lambda cmd, **kw: envs.append(kw["env"]) or object())
    settings = Settings()
    manager.VllmLauncher().start(_spec(), 8210, 1, settings)
    assert envs[0]["PATH"].startswith(str(settings.vllm_python.parent))


@pytest.mark.parametrize("bad", [0, -1])
def test_max_num_seqs_must_be_positive(bad):
    with pytest.raises(ValidationError):
        _spec(max_num_seqs=bad)


def test_max_num_seqs_only_for_vllm_models():
    with pytest.raises(ValidationError, match="max_num_seqs is only meaningful"):
        ModelSpec(id="t", engine="trocr", hf_repo="org/t", max_num_seqs=8)


def test_only_the_models_vllm_011_cannot_load_use_the_second_vllm():
    """Moving a proven model to another vLLM is a decision, not a side effect.

    The list grows only for a model that cannot run on the default vLLM at all:
    Qwen3.5 bases, whose `qwen3_5` only `.venvs/vllm-next`'s transformers knows,
    and two Gemma 4 bases (E4B and 12B), which need transformers 5 as well
    (training-atr-models#83). A model appearing here for any other reason is the
    side effect this test exists to catch.

    ladder-med-qwen35-9b-v2 and qwen3.5-4b-german-kurrent-xvi-xix-line-v2
    (agentic_historian#903) are here for the first reason: Qwen/Qwen3.5-9B and
    -4B LoRAs, which vLLM 0.11 cannot load.
    """
    registry = load_registry(REPO_ROOT / "config" / "models.yaml")
    on_next = sorted(s.id for s in registry.all() if s.vllm_venv == "vllm-next")
    assert on_next == ["gemma4-12b-german-xix-v1", "gemma4-e4b-german-xix-v1",
                       "ladder-med-qwen35-9b-v2",
                       "qwen3.5-4b-german-kurrent-xvi-xix-line-v2",
                       "qwen3.5-4b-german-kurrent-xvi-xix-page-v1",
                       "qwen3.5-4b-german-xix-v2"]


def test_make_venvs_knows_every_venv_the_registry_names():
    registry = load_registry(REPO_ROOT / "config" / "models.yaml")
    script = (REPO_ROOT / "scripts" / "make_venvs.sh").read_text(encoding="utf-8")
    for venv in {s.vllm_venv for s in registry.all() if s.vllm_venv}:
        assert f" {venv})" in script or f" {venv} " in script, venv
        assert (Path(REPO_ROOT) / "engines" / venv / "requirements.txt").exists(), venv


def test_vllm_args_reach_the_command(monkeypatch):
    monkeypatch.setattr(manager, "gpu_budget",
                        lambda spec, gpu, settings: manager.Budget(0.5, "test"))
    monkeypatch.setattr(manager, "resolve_model_path", lambda spec, settings: "/merged/m")
    launched = []
    monkeypatch.setattr(manager.subprocess, "Popen",
                        lambda cmd, **kw: launched.append(cmd) or object())
    spec = _spec(vllm_args=["--chat-template-content-format", "string"])
    manager.VllmLauncher().start(spec, 8210, 1, Settings())
    assert launched[0][-2:] == ["--chat-template-content-format", "string"]


def test_a_models_max_model_len_comes_after_the_global_one(monkeypatch):
    """vLLM's argparse takes the last of a repeated flag; the model's must be last."""
    monkeypatch.setattr(manager, "gpu_budget",
                        lambda spec, gpu, settings: manager.Budget(0.5, "test"))
    monkeypatch.setattr(manager, "resolve_model_path", lambda spec, settings: "/merged/m")
    launched = []
    monkeypatch.setattr(manager.subprocess, "Popen",
                        lambda cmd, **kw: launched.append(cmd) or object())
    settings = Settings()
    settings.vllm_max_model_len = 8192
    manager.VllmLauncher().start(_spec(vllm_args=["--max-model-len", "16384"]), 8210, 1, settings)
    cmd = launched[0]
    last = len(cmd) - 1 - cmd[::-1].index("--max-model-len")
    assert cmd[last + 1] == "16384"


@pytest.mark.parametrize("owned", ["--port", "--gpu-memory-utilization=0.9", "--host"])
def test_vllm_args_cannot_take_the_launchers_flags(owned):
    with pytest.raises(ValidationError, match="the launcher sets those itself"):
        _spec(vllm_args=[owned, "1"])


def test_vllm_args_only_for_vllm_models():
    with pytest.raises(ValidationError, match="vllm_args is only meaningful"):
        ModelSpec(id="t", engine="trocr", hf_repo="org/t", vllm_args=["--x"])


def test_apertus_is_the_only_model_on_its_vllm():
    registry = load_registry(REPO_ROOT / "config" / "models.yaml")
    on_apertus = sorted(s.id for s in registry.all() if s.vllm_venv == "vllm-apertus")
    assert on_apertus == ["apertus-1.5-8b", "apertus-1.5-8b-line",
                          "apertus-1.5-8b-strip4", "apertus-1.5-8b-strip4-x2"]
    spec = registry.get("apertus-1.5-8b")
    assert spec.vllm_args == ["--chat-template-content-format", "string",
                              "--max-model-len", "16384",
                              "--safetensors-load-strategy", "prefetch",
                              "--max-num-batched-tokens", "16384",
                              "--kv-cache-memory-bytes", "3221225472"]


APERTUS = ("apertus-1.5-8b", "apertus-1.5-8b-line",
           "apertus-1.5-8b-strip4", "apertus-1.5-8b-strip4-x2")


def test_apertus_prefills_a_whole_page_in_one_chunk():
    """A page is one image of ~7 750 tokens; split across prefill chunks it
    crashed the EngineCore (2026-10-27). The chunk must hold the whole context."""
    registry = load_registry(REPO_ROOT / "config" / "models.yaml")
    for model_id in APERTUS:
        args = registry.get(model_id).vllm_args
        batched = int(args[args.index("--max-num-batched-tokens") + 1])
        context = int(args[args.index("--max-model-len") + 1])
        assert batched >= context, model_id


def test_apertus_leaves_the_vision_encoder_its_peak():
    """The fp32 vision tokenizer needs ~7-9 GiB for one 1.96 MP page, which
    vLLM's profile does not see; with the KV cache sized from
    --gpu-memory-utilization the first page ran the card out of memory
    (2026-10-28). The cache is fixed instead, and must still hold one context."""
    registry = load_registry(REPO_ROOT / "config" / "models.yaml")
    kv_bytes_per_token = 32 * 8 * 128 * 2 * 2      # layers x KV heads x dim x K,V x bf16
    for model_id in APERTUS:
        args = registry.get(model_id).vllm_args
        kv = int(args[args.index("--kv-cache-memory-bytes") + 1])
        context = int(args[args.index("--max-model-len") + 1])
        assert context * kv_bytes_per_token <= kv <= 4 * 2**30, model_id
