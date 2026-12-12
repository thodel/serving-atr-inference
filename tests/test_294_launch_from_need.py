"""#294: a launch is held against what a measured launch needed.

Until #294 the launcher knew only ``vram_mb``: it went ahead from 1.15x of it, and
for a 4B Qwen3-VL that is 13800 MiB where 15955 are needed. Between the two it
loaded 8.8 GB of weights and died a minute later. The measured need now raises the
minimum, and only raises it: what fitted and came up before still does.
"""

from __future__ import annotations

import types

import pytest

from atr_serving import manager
from atr_serving.config import REPO_ROOT, Settings
from atr_serving.manager import (
    GRANT_LOSS_MB,
    MIN_HEADROOM,
    ManagerError,
    gpu_budget,
    launch_max_model_len,
    launch_minimum_mb,
    measured_minimum_mb,
    plan_gpu_budget,
)
from atr_serving.registry import ModelSpec, VramMeasurement, load_registry

TOTAL, CARD, RESERVE = 46068, 45517, 2048       # nvidia-smi, vLLM, kept free
NEED = 8797 + 4854 + 2304                       # 15955, at 16384 tokens


def _spec(*, venv: str | None = "vllm", kv: int | None = 2304, **kw) -> ModelSpec:
    measured = VramMeasurement(weights_mib=8797, overhead_mib=4854, kv_needed_mib=kv,
                               max_model_len=16384, vllm_venv=venv, host="srv",
                               measured_at="2026-12-12")
    return ModelSpec(**{"id": "m", "engine": "vllm", "hf_repo": "x/m", "vram_mb": 12000,
                        "vram_measured": measured, **kw})


def _settings(**kw) -> Settings:
    return Settings(api_key="k" * 32, **{"vllm_max_model_len": 16384, **kw})


def _card(monkeypatch, free: int) -> None:
    monkeypatch.setattr(manager.gpu_probe, "card_memory", lambda index: (free, TOTAL))


# ── the minimum ──────────────────────────────────────────────────────────────

def test_the_launch_of_14_september_is_refused_before_it_loads(monkeypatch):
    """0.35 of the card came up 31 MiB short. 1.15 x 12000 let it through."""
    free = int(0.35 * TOTAL) + RESERVE
    assert free - RESERVE > 12000 * MIN_HEADROOM
    _card(monkeypatch, free)
    with pytest.raises(ManagerError, match=f"needs at least {NEED + GRANT_LOSS_MB} MiB"):
        gpu_budget(_spec(), 1, _settings())


def test_what_is_granted_at_the_minimum_survives_the_rounding(monkeypatch):
    """vLLM gets a floored fraction of 45517, not the MiB computed from 46068."""
    for extra in range(0, 500, 7):
        _card(monkeypatch, NEED + GRANT_LOSS_MB + RESERVE + extra)
        assert gpu_budget(_spec(), 1, _settings()).utilisation * CARD >= NEED


def test_a_measurement_never_lowers_the_minimum_or_the_grant(monkeypatch):
    small = _spec(vram_mb=30000)
    assert launch_minimum_mb(small, _settings()) == 34500
    _card(monkeypatch, 44000)
    assert gpu_budget(_spec(), 1, _settings()).utilisation == 0.41      # 12000 x 1.6, as before


def test_a_vram_mb_that_buys_too_little_is_raised_to_the_need():
    budget = plan_gpu_budget(8465, 40000, TOTAL, measured_mb=NEED + GRANT_LOSS_MB)
    assert budget.utilisation * CARD >= NEED > 8465 * 1.6
    assert "measured need" in budget.reason


def test_a_floor_refuses_below_itself():
    """No launch stated a KV need: less than weights + overhead is still too little."""
    assert measured_minimum_mb(_spec(kv=None), _settings()) == 8797 + 4854 + GRANT_LOSS_MB


# ── what a measurement may speak for ─────────────────────────────────────────

@pytest.mark.parametrize("measured_in", ["vllm-next", None])
def test_a_measurement_from_another_venv_refuses_nothing(measured_in):
    assert measured_minimum_mb(_spec(venv=measured_in), _settings()) == 0
    assert launch_minimum_mb(_spec(venv=measured_in), _settings()) == 13800


def test_a_model_with_its_own_venv_is_judged_by_that_one():
    assert measured_minimum_mb(_spec(venv="vllm-next", vllm_venv="vllm-next"), _settings()) > 0


def test_an_unmeasured_model_is_sized_as_before():
    spec = ModelSpec(id="m", engine="vllm", hf_repo="x/m", vram_mb=12000)
    assert launch_minimum_mb(spec, _settings()) == 13800


def test_the_kv_need_follows_the_context_the_launch_asks_for():
    half = _settings(vllm_max_model_len=8192)
    assert measured_minimum_mb(_spec(), half) == 8797 + 4854 + 1152 + GRANT_LOSS_MB
    for args in (["--max-model-len", "16384"], ["--max-model-len=16384"]):
        spec = _spec(vllm_args=args)                  # comes last, wins
        assert launch_max_model_len(spec, half) == 16384
        assert measured_minimum_mb(spec, half) == NEED + GRANT_LOSS_MB


# ── one number everywhere ────────────────────────────────────────────────────

def test_the_manager_asks_for_what_the_launcher_asks_for():
    """Were they different, the manager would evict a model for a launch the
    launcher then refuses."""
    stub = types.SimpleNamespace(settings=_settings())
    need = manager.ModelManager._need_mb(stub, _spec())
    assert need == NEED + GRANT_LOSS_MB + RESERVE
    for free, fits in ((need, True), (need - 1, False)):
        budget = plan_gpu_budget(12000, free, TOTAL,
                                 measured_mb=measured_minimum_mb(_spec(), _settings()))
        assert (budget is not None) is fits


def test_every_measurement_in_the_registry_names_the_venv_that_serves_its_model():
    """Otherwise it is a measurement the launcher ignores without saying so."""
    models = [m for m in load_registry(REPO_ROOT / "config" / "models.yaml").all()
              if m.vram_measured is not None]
    assert models
    silent = [m.id for m in models if not measured_minimum_mb(m, Settings(api_key="k" * 32))]
    assert silent == []
