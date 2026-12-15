"""A LoRA adapter without a merged copy fails before vLLM starts, and says why (#302).

On 14.12.2026 ``ladder-med-qwen35-9b-v2`` was launched as ``vllm serve`` of a
hub repository holding only an adapter; every request got "vLLM process exited
(code 1) during startup; see the gateway journal", and the journal's traceback
did not name ``merge_loras.py`` either.
"""

from __future__ import annotations

import pytest

from atr_serving import hf_cache
from atr_serving.config import REPO_ROOT, Settings
from atr_serving.manager import ManagerError, ModelManager, unmerged_adapter
from atr_serving.registry import load_registry

QWEN35 = "ladder-med-qwen35-9b-v2"          # vllm-next, hf_repo dh-unibe/…, an adapter
HEBREW = "qwen3vl-8b-hebrew"
ADAPTER = {"adapter_config.json", "adapter_model.safetensors", "README.md"}
MODEL = {"config.json", "model.safetensors", "README.md"}


@pytest.fixture(autouse=True)
def _no_card(monkeypatch):
    monkeypatch.setattr("atr_serving.manager.gpu_probe.card_memory", lambda index: None)


def _registry():
    return load_registry(REPO_ROOT / "config" / "models.yaml")


def _settings(tmp_path, **kw):
    return Settings(vllm_vram_budget_mb=60000, vllm_gpu=1, vllm_port_base=8210,
                    vllm_merged_dir=tmp_path / "merged", **kw)


# ── the check ───────────────────────────────────────────────────────────────

def test_an_adapter_without_a_merged_copy_names_the_merge(tmp_path):
    spec = _registry().get(QWEN35)
    asked = []
    said = unmerged_adapter(spec, _settings(tmp_path),
                            files_of=lambda repo, ref: asked.append((repo, ref)) or ADAPTER)
    assert asked == [("dh-unibe/ladder-med-qwen35-9b-v2", "main")]
    assert "dh-unibe/ladder-med-qwen35-9b-v2 is a LoRA adapter, not a model" in said
    assert str(tmp_path / "merged" / QWEN35) in said
    assert ".venvs/vllm-next/bin/python scripts/merge_loras.py --only ladder-med-qwen35-9b-v2" in said


def test_a_full_model_repo_is_not_an_adapter(tmp_path):
    spec = _registry().get(QWEN35)
    assert unmerged_adapter(spec, _settings(tmp_path), files_of=lambda r, f: MODEL) is None
    both = ADAPTER | {"config.json"}
    assert unmerged_adapter(spec, _settings(tmp_path), files_of=lambda r, f: both) is None


def test_a_merged_copy_is_what_starts_and_the_hub_is_not_asked(tmp_path):
    merged = tmp_path / "merged" / QWEN35
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    spec = _registry().get(QWEN35)
    assert unmerged_adapter(spec, _settings(tmp_path),
                            files_of=lambda r, f: pytest.fail("the hub was asked")) is None


def test_no_file_list_is_no_answer(tmp_path):
    spec = _registry().get(QWEN35)
    assert unmerged_adapter(spec, _settings(tmp_path), files_of=lambda r, f: None) is None
    assert unmerged_adapter(spec, _settings(tmp_path), files_of=lambda r, f: set()) is None


def test_the_default_vllm_is_named_when_the_entry_names_none(tmp_path):
    spec = _registry().get(HEBREW)
    said = unmerged_adapter(spec, _settings(tmp_path), files_of=lambda r, f: ADAPTER)
    assert ".venvs/vllm/bin/python scripts/merge_loras.py --only qwen3vl-8b-hebrew" in said


def test_an_engine_that_is_not_vllm_is_not_checked(tmp_path):
    spec = _registry().get("kraken-medieval-german-v2")
    assert unmerged_adapter(spec, _settings(tmp_path),
                            files_of=lambda r, f: pytest.fail("asked")) is None


# ── the launch ──────────────────────────────────────────────────────────────

class _Handle:
    def __init__(self, port):
        self.port, self.terminated = port, False

    def is_healthy(self):
        return True

    def terminate(self):
        self.terminated = True


class _Launcher:
    def __init__(self):
        self.starts, self.handles = [], {}

    def start(self, spec, port, gpu, settings):
        self.starts.append(spec.id)
        self.handles[spec.id] = h = _Handle(port)
        return h


def test_the_launch_is_refused_before_vllm_starts_and_nothing_is_evicted(tmp_path):
    launcher = _Launcher()
    files = {"dh-unibe/ladder-med-qwen35-9b-v2": ADAPTER}
    m = ModelManager(_registry(), _settings(tmp_path), launcher=launcher,
                     sleep=lambda s: None, repo_files=lambda repo, ref: files.get(repo, MODEL))
    m.ensure_resident(HEBREW)
    with pytest.raises(ManagerError, match=r"is a LoRA adapter, not a model.*merge_loras.py --only "
                                           r"ladder-med-qwen35-9b-v2"):
        m.ensure_resident(QWEN35)
    assert launcher.starts == [HEBREW], "vllm serve was never run for the adapter"
    assert m.resident_model_ids() == [HEBREW] and not launcher.handles[HEBREW].terminated


def test_a_merged_adapter_starts(tmp_path):
    merged = tmp_path / "merged" / QWEN35
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    launcher = _Launcher()
    m = ModelManager(_registry(), _settings(tmp_path), launcher=launcher,
                     sleep=lambda s: None, repo_files=lambda repo, ref: ADAPTER)
    m.ensure_resident(QWEN35)
    assert launcher.starts == [QWEN35]


# ── which files a repository holds ──────────────────────────────────────────

SHA = "a" * 40


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def test_the_cache_answers_without_the_hub(tmp_path):
    snap = tmp_path / "models--dh-unibe--m" / "snapshots" / SHA
    snap.mkdir(parents=True)
    (snap / "adapter_config.json").write_text("{}")
    (tmp_path / "models--dh-unibe--m" / "refs").mkdir()
    (tmp_path / "models--dh-unibe--m" / "refs" / "main").write_text(SHA)
    got = hf_cache.repo_files("dh-unibe/m", "main", env={}, cache=tmp_path,
                              get=lambda *a, **k: pytest.fail("the hub was asked"))
    assert got == {"adapter_config.json"}


def test_the_hub_answers_when_the_cache_does_not(tmp_path):
    seen = {}

    def get(url, headers, timeout):
        seen.update(url=url, headers=headers, timeout=timeout)
        return _Resp(200, [{"type": "file", "path": "adapter_config.json"},
                           {"type": "directory", "path": "sub"},
                           {"type": "file", "path": "sub/x.json"}])

    got = hf_cache.repo_files("dh-unibe/m", "main", env={"HF_TOKEN": "hf_x"}, cache=tmp_path, get=get)
    assert got == {"adapter_config.json", "sub"}
    assert seen["url"] == "https://huggingface.co/api/models/dh-unibe/m/tree/main"
    assert seen["headers"] == {"Authorization": "Bearer hf_x"}
    assert seen["timeout"] == hf_cache.HUB_TREE_TIMEOUT_S


def test_a_hub_that_refuses_or_fails_is_no_answer(tmp_path):
    assert hf_cache.repo_files("dh-unibe/m", "main", env={}, cache=tmp_path,
                               get=lambda *a, **k: _Resp(401, {})) is None

    def boom(*a, **k):
        raise OSError("no network")

    assert hf_cache.repo_files("dh-unibe/m", "main", env={}, cache=tmp_path, get=boom) is None
    assert hf_cache.repo_files("not-a-repo", "main", env={}, cache=tmp_path, get=boom) is None


def test_the_token_file_is_read_when_no_variable_names_one(tmp_path):
    (tmp_path / "token").write_text("hf_file\n")
    seen = {}
    hf_cache.repo_files("dh-unibe/m", "main", env={"HF_HOME": str(tmp_path)}, cache=tmp_path / "c",
                        get=lambda url, headers, timeout: seen.update(headers) or _Resp(404, {}))
    assert seen == {"Authorization": "Bearer hf_file"}
