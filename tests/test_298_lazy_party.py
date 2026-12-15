"""#298: party is a lazy engine. The gateway starts it with its next call and stops it after idle.

party held 14.6 GB on card 1 as an always-on unit. The registry said 2000 MB and
``pinned``, and the vLLM models on that card were refused for the room
(agentic_historian#903). training-atr-models#432 measured party behind blla at
19-37 % CER. agentic_historian#945 now calls it only when kraken is empty.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from atr_serving import lazy_engines as le
from atr_serving.api.schemas import Line, RecognitionResult
from atr_serving.app import create_app
from atr_serving.config import Settings
from atr_serving.engine_activity import EngineActivity
from atr_serving.manager import GpuBusyError
from atr_serving.registry import load_registry
from atr_serving.units import RestartResult

HEADERS = {"X-API-Key": "test-key"}
IMG = ("image", b"\x89PNG\r\n\x1a\n-fake", "image/png")


@dataclass
class _Lease:
    model: str = "ladder-med-qwen35-9b-v2"
    holder: str = "third_reading"
    expires_at: float = 2_000_000_000.0
    state: str = "held"


class _Leases:
    def __init__(self, lease=None):
        self.lease = lease

    def on_card(self, card):
        return self.lease if card == 1 else None


class _Manager:
    def __init__(self, raises=None, evicts=()):
        self.raises, self.evicts, self.asked = raises, list(evicts), []

    def make_room_for_engine(self, spec):
        self.asked.append(spec.id)
        if self.raises:
            raise self.raises
        return self.evicts


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class World:
    """systemd, the card and party's /health, faked and logged in one list."""

    def __init__(self, *, active=False, health=("up",), manager=None, leases=None,
                 start_ok=True, settings=None):
        self.log: list[tuple[str, str]] = []
        self.active = active
        self.health = list(health)
        self.start_ok = start_ok
        self.settings = settings or Settings(api_key="test-key", engine_wake_timeout_s=3)
        self.registry = load_registry(self.settings.models_config)
        self.activity = EngineActivity(clock=_Clock())
        self.manager = manager or _Manager()
        self.lazy = le.LazyEngines(
            self.settings, lambda: self.registry, self.manager, self.activity,
            leases or _Leases(), is_active=self.is_active, start_unit=self.start,
            stop_unit=self.stop, probe=self.probe, clock=self.activity._clock)

    def is_active(self, unit):
        self.log.append(("is-active", unit))
        return self.active

    def start(self, unit):
        self.log.append(("start", unit))
        if self.start_ok:
            self.active = True
            return RestartResult(ok=True)
        return RestartResult(ok=False, detail="Unit atr-party.service not found.")

    def stop(self, unit):
        self.log.append(("stop", unit))
        self.active = False
        return RestartResult(ok=True)

    def probe(self, url):
        self.log.append(("probe", url))
        return self.health.pop(0) if len(self.health) > 1 else self.health[0]

    def actions(self):
        return [a for a, _ in self.log if a in ("start", "stop")]


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    monkeypatch.setattr(le, "WAKE_POLL_S", 0)


def wake(world, engine="party"):
    asyncio.run(world.lazy.wake(engine))


# ── the registry says what runs ─────────────────────────────────────────────

def test_party_is_lazy_and_its_vram_is_what_it_holds():
    spec = load_registry(Settings().models_config).get("party")
    assert spec.residency == "lazy"
    assert spec.vram_mb >= 14568, "measured 14568 MiB on card 1, 12.12.2026"


def test_only_party_is_a_lazy_engine():
    w = World()
    assert w.lazy.is_lazy("party")
    assert not w.lazy.is_lazy("kraken") and not w.lazy.is_lazy("trocr")
    assert w.lazy.is_lazy_unit("atr-party.service")
    assert not w.lazy.is_lazy_unit("atr-kraken.service")


# ── wake ────────────────────────────────────────────────────────────────────

def test_a_call_to_a_stopped_party_makes_room_starts_it_and_waits_for_health():
    w = World(active=False, health=("down", "down", "up"))
    wake(w)
    assert w.manager.asked == ["party"]
    assert w.actions() == ["start"]
    assert [a for a, _ in w.log].count("probe") == 3


def test_a_running_party_is_left_alone():
    w = World(active=True)
    wake(w)
    assert w.actions() == [] and w.manager.asked == []


def test_when_systemd_cannot_say_the_call_goes_out_as_before():
    w = World(active=None)
    wake(w)
    assert w.actions() == [] and w.manager.asked == []


def test_an_engine_that_is_not_lazy_is_never_started():
    w = World(active=False)
    wake(w, "kraken")
    assert w.log == []


def test_a_lease_on_the_card_keeps_party_down():
    w = World(active=False, leases=_Leases(_Lease()))
    with pytest.raises(le.EngineWakeError, match="leased to ladder-med-qwen35-9b-v2"):
        wake(w)
    assert w.actions() == [] and w.manager.asked == []


def test_a_restoring_lease_does_not_block_the_wake():
    w = World(active=False, leases=_Leases(_Lease(state="restoring")))
    wake(w)
    assert w.actions() == ["start"]


def test_a_full_card_refuses_the_call_and_starts_nothing():
    busy = GpuBusyError("GPU 1 has 9000 MB free, party needs 19298 MB")
    w = World(active=False, manager=_Manager(raises=busy))
    with pytest.raises(le.EngineWakeError, match="does not fit"):
        wake(w)
    assert w.actions() == []


def test_a_failed_start_is_reported_with_systemds_words():
    w = World(active=False, start_ok=False)
    with pytest.raises(le.EngineWakeError, match="not found"):
        wake(w)


def test_a_party_that_never_answers_is_a_timeout_not_a_hang(monkeypatch):
    w = World(active=False, health=("down",))
    clock = w.activity._clock

    def probe(url):
        clock.t += 1.0
        return "down"
    w.lazy.probe = probe
    with pytest.raises(le.EngineWakeError, match="did not answer /health within 3s"):
        wake(w)


def test_busy_counts_as_up():
    w = World(active=False, health=("busy",))
    wake(w)
    assert w.actions() == ["start"]


# ── sweep ───────────────────────────────────────────────────────────────────

def idle(world, seconds):
    world.activity._clock.t += seconds


def test_an_idle_party_is_stopped():
    w = World(active=True)
    idle(w, 301)
    assert w.lazy.sweep() == ["atr-party.service"]
    assert w.actions() == ["stop"]


def test_a_recently_used_party_stays():
    w = World(active=True)
    w.activity.begin("party")
    w.activity.end("party")
    idle(w, 120)
    assert w.lazy.sweep() == [] and w.actions() == []


def test_a_call_in_flight_keeps_party_up_however_long_it_takes():
    w = World(active=True)
    idle(w, 301)
    w.activity.begin("party")
    assert w.lazy.sweep() == [] and w.actions() == []


def test_a_party_busy_for_someone_else_stays():
    w = World(active=True, health=("busy",))
    idle(w, 301)
    assert w.lazy.sweep() == [] and w.actions() == []


def test_a_stopped_party_is_not_stopped_again():
    w = World(active=False)
    idle(w, 301)
    assert w.lazy.sweep() == [] and w.actions() == []


# ── a stop that waits for nobody (15.12.2026) ───────────────────────────────

def test_the_sweep_queues_the_stop_with_no_block(monkeypatch):
    calls = []
    monkeypatch.setattr(le.units, "run_systemctl", lambda *a: (calls.append(a), (0, ""))[1])
    lazy = le.LazyEngines(Settings(api_key="k"), lambda: None, None, EngineActivity())
    assert lazy.stop_unit("atr-party.service").ok
    assert calls == [("stop", "--no-block", "atr-party.service")]


def test_the_unload_route_still_waits_for_its_stop(monkeypatch):
    calls = []
    monkeypatch.setattr(le.units, "run_systemctl", lambda *a: (calls.append(a), (0, ""))[1])
    le.units.stop_unit("atr-party.service")
    assert calls == [("stop", "atr-party.service")]


def test_a_slow_stop_is_confirmed_on_a_later_tick_and_not_sent_twice():
    w = World(active=True)
    w.stop = lambda unit: (w.log.append(("stop", unit)), RestartResult(ok=True))[1]
    w.lazy.stop_unit = w.stop
    idle(w, 301)
    assert w.lazy.sweep() == ["atr-party.service"]
    assert "party" in w.lazy._stopping            # party is still in its startup hook
    idle(w, 30)
    w.lazy.sweep()
    assert w.actions() == ["stop"], "a queued stop is not sent again"
    w.active = False                               # 78 s later it is through
    idle(w, 48)
    w.lazy.sweep()
    assert w.lazy._stopping == {}


def test_a_stop_that_never_lands_is_reported_and_tried_again():
    w = World(active=True)
    w.stop = lambda unit: (w.log.append(("stop", unit)), RestartResult(ok=True))[1]
    w.lazy.stop_unit = w.stop
    idle(w, 301)
    w.lazy.sweep()
    idle(w, le.STOP_WARN_S + 1)
    w.lazy.sweep()                                 # reported, dropped
    w.lazy.sweep()                                 # and queued again
    assert w.actions() == ["stop", "stop"]


def test_a_wake_overtakes_a_queued_stop():
    w = World(active=True)
    idle(w, 301)
    w.lazy.sweep()
    assert "party" in w.lazy._stopping and w.active is False
    wake(w)
    assert w.actions() == ["stop", "start"]
    assert w.lazy._stopping == {}


# ── headroom leases ─────────────────────────────────────────────────────────

def test_a_lease_end_leaves_a_lazy_party_down_and_restarts_the_rest():
    w = World()
    assert w.lazy.restore_unit("atr-party.service").ok
    assert w.actions() == []
    w.lazy.restore_unit("atr-trocr.service")
    assert w.log == [("start", "atr-trocr.service")]


@pytest.mark.parametrize("load_state, expected", [
    ("loaded", False), ("not-found", None), ("", None)])
def test_a_unit_systemd_does_not_know_is_not_ours_to_start(monkeypatch, load_state, expected):
    calls = []

    def systemctl(*args):
        calls.append(args)
        if args[0] == "is-active":
            return 3, "inactive"
        return 0, load_state
    monkeypatch.setattr(le.units, "run_systemctl", systemctl)
    assert le.unit_running("atr-party.service") is expected


def test_a_running_unit_needs_no_second_question(monkeypatch):
    calls = []
    monkeypatch.setattr(le.units, "run_systemctl",
                        lambda *a: (calls.append(a), (0, "active"))[1])
    assert le.unit_running("atr-party.service") is True
    assert calls == [("is-active", "atr-party.service")]


# ── through the gateway ─────────────────────────────────────────────────────

class Party:
    def __init__(self, world):
        self.world, self.calls = world, 0

    async def recognize(self, image, filename, content_type, model, lines=None):
        self.world.log.append(("read", "party"))
        self.calls += 1
        return RecognitionResult(model=model, engine="party", text="Raths buecher",
                                 lines=[Line(order=0, text="Raths buecher")], version="0.1.0")


def gateway(world):
    app = create_app(Settings(api_key="test-key", require_auth=True))
    world.lazy.activity = app.state.engine_activity
    app.state.lazy_engines = world.lazy
    party = Party(world)
    app.state.engine_clients = {"party": party}
    return TestClient(app), party


def test_recognize_with_party_wakes_it_before_the_read():
    w = World(active=False)
    c, party = gateway(w)
    r = c.post("/recognize", headers=HEADERS, files={"image": IMG}, data={"model": "party"})
    assert r.status_code == 200, r.text
    assert w.actions() == ["start"]
    order = [a for a, _ in w.log if a in ("start", "read")]
    assert order == ["start", "read"]


def test_a_party_that_cannot_wake_is_a_503():
    w = World(active=False, leases=_Leases(_Lease()))
    c, party = gateway(w)
    r = c.post("/recognize", headers=HEADERS, files={"image": IMG}, data={"model": "party"})
    assert r.status_code == 503
    assert "leased" in r.json()["detail"]
    assert party.calls == 0


def test_health_marks_party_lazy_so_down_is_not_an_outage():
    w = World()
    c, _ = gateway(w)
    engines = {e["name"]: e for e in c.get("/health").json()["engines"]}
    assert engines["party"]["lazy"] is True
    assert engines["kraken"].get("lazy") is None
