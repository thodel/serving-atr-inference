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
    MIN_HEADROOM,
    ManagerError,
    gpu_budget,
    grant_covering,
    launch_max_model_len,
    launch_minimum_mb,
    measured_minimum_mb,
    plan_gpu_budget,
)
from atr_serving.registry import ModelSpec, VramMeasurement, load_registry

TOTAL, CARD, RESERVE = 46068, 45517, 2048       # nvidia-smi, vLLM, kept free
NEED = 8797 + 4854 + 2304                       # 15955, at 16384 tokens
LEAST = 16585                                   # 0.36 of the card: 0.35 is 31 MiB short


def _spec(*, venv: str | None = "vllm", kv: int | None = 2304, **kw) -> ModelSpec:
    measured = VramMeasurement(weights_mib=8797, overhead_mib=4854, kv_needed_mib=kv,
                               max_model_len=16384, vllm_venv=venv, card_mib=CARD, host="srv",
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
    with pytest.raises(ManagerError, match=f"needs at least {LEAST} MiB"):
        gpu_budget(_spec(), 1, _settings())


def test_what_is_granted_at_the_minimum_survives_the_rounding(monkeypatch):
    """vLLM gets a floored fraction of 45517, not the MiB computed from 46068."""
    for extra in range(0, 500, 7):
        _card(monkeypatch, LEAST + RESERVE + extra)
        assert gpu_budget(_spec(), 1, _settings()).utilisation * CARD >= NEED


def test_the_minimum_is_exact_to_the_mebibyte():
    """One MiB less and the floored share no longer gives vLLM the need."""
    for need in range(9000, 40000, 113):
        least = grant_covering(need, CARD)
        assert manager._floor2(least / TOTAL) * CARD >= need
        assert manager._floor2((least - 1) / TOTAL) * CARD < need


def test_the_launch_of_15_october_that_ran_is_not_refused(monkeypatch):
    """medieval-v3 at 8192 tokens, 17807 MiB free: need 14755, and it came up at 0.34.
    A flat margin for the rounding would have refused it by 20 MiB."""
    _card(monkeypatch, 17807)
    spec = _spec(vram_measured=VramMeasurement(
        weights_mib=8797, overhead_mib=4806, kv_needed_mib=1152, max_model_len=8192,
        vllm_venv="vllm", card_mib=CARD, host="srv", measured_at="2026-12-12"))
    assert gpu_budget(spec, 1, _settings(vllm_max_model_len=8192)).utilisation == 0.34


def test_a_measurement_never_lowers_the_minimum_or_the_grant(monkeypatch):
    small = _spec(vram_mb=30000)
    assert launch_minimum_mb(small, _settings()) == 34500
    _card(monkeypatch, 44000)
    assert gpu_budget(_spec(), 1, _settings()).utilisation == 0.41      # 12000 x 1.6, as before


def test_a_vram_mb_that_buys_too_little_is_raised_to_the_need():
    budget = plan_gpu_budget(8465, 40000, TOTAL, measured_mb=LEAST)
    assert budget.utilisation * CARD >= NEED > 8465 * 1.6
    assert "measured need" in budget.reason


def test_a_floor_refuses_below_itself():
    """No launch stated a KV need: less than weights + overhead is still too little."""
    assert measured_minimum_mb(_spec(kv=None), _settings()) == grant_covering(8797 + 4854, CARD)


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
    assert measured_minimum_mb(_spec(), half) == grant_covering(8797 + 4854 + 1152, CARD)
    for args in (["--max-model-len", "16384"], ["--max-model-len=16384"]):
        spec = _spec(vllm_args=args)                  # comes last, wins
        assert launch_max_model_len(spec, half) == 16384
        assert measured_minimum_mb(spec, half) == LEAST


# ── one number everywhere ────────────────────────────────────────────────────

def test_the_manager_asks_for_what_the_launcher_asks_for():
    """Were they different, the manager would evict a model for a launch the
    launcher then refuses."""
    stub = types.SimpleNamespace(settings=_settings())
    need = manager.ModelManager._need_mb(stub, _spec())
    assert need == LEAST + RESERVE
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
