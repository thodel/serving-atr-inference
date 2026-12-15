"""#302: a cold start that would load an unmerged LoRA adapter is refused.

vLLM loads a fine-tune's hub repo. When that repo is a LoRA that was never
merged into its base, the directory holds ``adapter_config.json`` and the
adapter weights and no ``config.json``, vLLM dies during startup, and the
journal shows "ensure the presence of a 'config.json'" — the missing file,
not the missing merge (14.12.2026, ``ladder-med-qwen35-9b-v2``). The gateway
now refuses the start before it launches anything, and the refusal names the
merge step and the venv that does it; the 502 carries the same text.

The source of truth is a file list, never weights: the hub cache this box
already resolved, then the hub's tree API, then a local directory. A list
that cannot be read refuses nothing — a start that can work must not fail
because the check could not.
"""

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atr_serving import gpu as gpu_probe
from atr_serving import manager as manager_mod
from atr_serving.config import Settings
from atr_serving.manager import (
    ManagerError,
    ModelManager,
    unmerged_adapter_refusal,
)
from atr_serving.registry import ModelSpec, Registry

ADAPTER = "dh-unibe/some-lora-adapter"
FULL = "dh-unibe/some-full-model"
ADAPTER_FILES = frozenset({
    "adapter_config.json", "adapter_model.safetensors", "README.md",
})
FULL_FILES = frozenset({
    "config.json", "model-00001-of-00002.safetensors", "tokenizer.json",
})


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        vllm_gpu=1,
        vllm_port_base=8410,
        vllm_merged_dir=tmp_path / "merged",
        vllm_vram_budget_mb=24000,
    )


def make_spec(**overrides) -> ModelSpec:
    fields = {
        "id": "some-adapter",
        "engine": "vllm",
        "hf_repo": ADAPTER,
        "base_model": "Qwen/Qwen3-VL-4B-Instruct",
        "vram_mb": 16000,
    }
    fields.update(overrides)
    return ModelSpec(**fields)


def stub_listing(monkeypatch, listing):
    monkeypatch.setattr(manager_mod, "_source_file_names",
                        lambda spec, env=None: listing)


def test_an_unmerged_adapter_is_refused_and_the_message_names_the_merge_step(
        tmp_path, monkeypatch):
    stub_listing(monkeypatch, ADAPTER_FILES)
    refusal = unmerged_adapter_refusal(make_spec(), make_settings(tmp_path))
    assert refusal is not None
    assert "some-adapter" in refusal
    assert ADAPTER in refusal
    assert str(tmp_path / "merged" / "some-adapter") in refusal
    assert ".venvs/vllm/bin/python scripts/merge_loras.py --only some-adapter" in refusal


def test_the_venv_that_merges_is_the_one_the_entry_names(tmp_path, monkeypatch):
    stub_listing(monkeypatch, ADAPTER_FILES)
    spec = make_spec(vllm_venv="vllm-next")
    refusal = unmerged_adapter_refusal(spec, make_settings(tmp_path))
    assert refusal is not None
    assert ".venvs/vllm-next/bin/python scripts/merge_loras.py --only some-adapter" \
        in refusal


def test_a_merged_copy_is_a_full_model_and_is_not_refused(tmp_path, monkeypatch):
    """A merge into ``vllm_merged_dir`` is what the message tells you to do;
    after it, the start goes ahead — without the source being asked for a
    file list at all."""
    merged = tmp_path / "merged" / "some-adapter"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    stub_listing(monkeypatch, lambda *a, **k: pytest.fail("no file list for a merged copy"))
    assert unmerged_adapter_refusal(make_spec(), make_settings(tmp_path)) is None


def test_a_full_model_repo_is_served_as_before(tmp_path, monkeypatch):
    stub_listing(monkeypatch, FULL_FILES)
    spec = make_spec(hf_repo=FULL)
    assert unmerged_adapter_refusal(spec, make_settings(tmp_path)) is None


def test_a_list_that_cannot_be_read_refuses_nothing(tmp_path, monkeypatch):
    """401 on a gated repo, a hub that is down, a repo this token cannot see:
    the start goes ahead as before, and the failure it gets is the one vLLM
    used to give — not an invented refusal."""
    stub_listing(monkeypatch, None)
    assert unmerged_adapter_refusal(make_spec(), make_settings(tmp_path)) is None


def test_a_non_vllm_entry_is_not_touched(tmp_path, monkeypatch):
    stub_listing(monkeypatch, ADAPTER_FILES)
    spec = ModelSpec(id="kraken-x", engine="kraken", local_path="/x/w.mlmodel")
    assert unmerged_adapter_refusal(spec, make_settings(tmp_path)) is None


def test_an_unmerged_local_adapter_is_refused_the_same_way(tmp_path, monkeypatch):
    adapter = tmp_path / "adapters" / "some-adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_text("")
    spec = make_spec(hf_repo=None, local_path=str(adapter))
    refusal = unmerged_adapter_refusal(spec, make_settings(tmp_path))
    assert refusal is not None
    assert str(adapter) in refusal
    assert "merge_loras.py --only some-adapter" in refusal


def test_the_hub_cache_answers_before_the_network(tmp_path, monkeypatch):
    """The cache in the layout hf_cache reads the revision from is what this
    box already resolved: it answers without a network, and the tree API is
    not asked."""
    repo = ADAPTER
    root = tmp_path / "hub" / ("models--" + repo.replace("/", "--"))
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("abc123")
    snapshot = root / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "adapter_config.json").write_text("{}")
    (snapshot / "adapter_model.safetensors").write_text("")
    (snapshot / "README.md").write_text("")
    (snapshot / ".gitattributes").write_text("")
    monkeypatch.setattr(manager_mod, "_hub_api_names",
                        lambda r, ref: pytest.fail("the network must not be asked"))
    names = manager_mod._source_file_names(
        make_spec(), env={"HF_HUB_CACHE": str(tmp_path / "hub")})
    assert names is not None
    # The snapshot carries .gitattributes and directories on top of the
    # adapter files; the check reads memberships, so the extra names stay.
    assert ADAPTER_FILES.issubset(names)


def test_the_tree_api_is_asked_only_when_the_cache_is_silent(tmp_path, monkeypatch):
    monkeypatch.setattr(manager_mod, "_hub_cache_names",
                        lambda repo, ref, env=None: None)
    monkeypatch.setattr(manager_mod, "_hub_api_names",
                        lambda repo, ref: ADAPTER_FILES)
    assert manager_mod._source_file_names(make_spec()) == ADAPTER_FILES


def test_the_tree_api_answers_names_only_and_none_when_the_hub_cannot_say(
        monkeypatch):
    """File list only, never weights — and a 404, an offline network or an
    unreadable bodies all answer None, which refuses nothing."""
    requests_seen = []
    real_client = httpx.Client

    def install(handler):
        def client(**kwargs):
            return real_client(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(manager_mod.httpx, "Client", client)

    def not_found(request):
        requests_seen.append(str(request.url))
        return httpx.Response(404, json={"error": "Not Found"})

    install(not_found)
    assert manager_mod._hub_api_names("dh-unibe/no-such-repo", "main") is None
    assert "/api/models/dh-unibe/no-such-repo/tree/main" in requests_seen[-1]

    def offline(request):
        raise httpx.ConnectError("offline", request=request)

    install(offline)
    assert manager_mod._hub_api_names(ADAPTER, "main") is None

    def listing(request):
        requests_seen.append(str(request.url))
        return httpx.Response(200, json=[
            {"type": "file", "path": "adapter_config.json", "size": 10},
            {"type": "file", "path": "adapter_model.safetensors", "size": 12},
            {"type": "file", "path": "README.md", "size": 8},
            {"type": "directory", "path": "nested"},
        ])

    install(listing)
    assert manager_mod._hub_api_names(ADAPTER, "main") == ADAPTER_FILES
    assert requests_seen[-1].endswith("/tree/main")


class FakeHandle:
    def __init__(self, port: int) -> None:
        self.port = port
        self.pid = None
        self.terminated = False

    def is_healthy(self) -> bool:
        return True

    def terminate(self) -> None:
        self.terminated = True


class FakeLauncher:
    def __init__(self) -> None:
        self.started: list[tuple[str, int]] = []

    def start(self, spec, port, gpu, settings, env=None):
        self.started.append((spec.id, port))
        return FakeHandle(port)

    def stop(self, model_id, force=False):
        pass


def test_ensure_resident_refuses_before_anything_starts_or_is_evicted(
        tmp_path, monkeypatch):
    stub_listing(monkeypatch, ADAPTER_FILES)
    monkeypatch.setattr(gpu_probe, "card_memory", lambda index: None)
    launcher = FakeLauncher()
    mgr = ModelManager(Registry([make_spec()]), make_settings(tmp_path),
                       launcher=launcher)
    with pytest.raises(ManagerError) as err:
        mgr.ensure_resident("some-adapter")
    assert "merge_loras.py --only some-adapter" in str(err.value)
    assert launcher.started == [], "a refusal must not evict or launch"


def test_a_merged_adapter_still_starts_and_serves(tmp_path, monkeypatch):
    """Starts with a merged copy — the case the issue keeps as-is — go
    through the manager exactly as before."""
    merged = tmp_path / "merged" / "some-adapter"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    stub_listing(monkeypatch, lambda *a, **k: pytest.fail("no file list for a merged copy"))
    monkeypatch.setattr(gpu_probe, "card_memory", lambda index: None)
    launcher = FakeLauncher()
    mgr = ModelManager(Registry([make_spec()]), make_settings(tmp_path),
                       launcher=launcher)
    port = mgr.ensure_resident("some-adapter")
    assert launcher.started == [("some-adapter", port)]
