"""An engine unit that loads on demand and goes after idle (#298).

party ran as an always-on unit on card 1 and held 14.6 GB there, while the
registry said ``vram_mb: 2000, residency: pinned``. The vLLM models that share
that card were refused with 503 for want of the room (agentic_historian#903),
and the pipeline only ever used party's reading when kraken came back empty
(agentic_historian#945). training-atr-models#432 measured it at 19-37 % CER
behind blla, at 32-55 s a page. So party is ``residency: lazy`` now.

For a vLLM model ``lazy`` already meant something: the manager evicts it when
another model needs the card. An engine unit had no such reading; the field was
documentation. Here it gets one, through the two primitives #178 gave the
gateway:

- **wake.** A call to a lazy engine whose unit is not running starts it first.
  Room on the card is made the way a vLLM launch makes it (least recently used
  lazy vLLM models are evicted, or the call is refused with 503), and the call
  waits until the unit answers ``/health``. uvicorn answers only once the
  startup hook has loaded the model, so ``/health`` is the right signal.
- **sweep.** From the gateway's reaper tick: a lazy engine that has been idle
  for ``engine_unload_idle_s`` (300 s) is stopped, under the same rules as
  ``POST /engines/{name}/unload``. Nothing is stopped while this gateway has a
  call in flight to it, or while its own ``/health`` says it is busy (#149).

Two more rules:
- **Headroom leases (#474) win.** A lazy engine does not wake into a card that a
  lease holds for someone else. When a lease ends, the engine is not restarted:
  it comes back with its next call.
- **The ordering is what makes the sweep safe.** ``Tracked`` counts the call as
  in flight *before* ``wake`` asks whether the unit runs. The sweep checks the
  in-flight count and stops the unit under one lock, and ``wake`` checks the
  unit under the same lock. Whichever comes second sees the first.

A unit systemd cannot speak for (no systemd, or no such unit, as in CI) means
"cannot tell": nothing is started or stopped, and the call goes out as it always
did.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import threading
import time
from typing import Any, Callable

import httpx
from loguru import logger

from atr_serving import units
from atr_serving.clients import EngineError
from atr_serving.config import Settings
from atr_serving.engine_activity import EngineActivity
from atr_serving.manager import ManagerError
from atr_serving.registry import ModelSpec

__all__ = ["EngineWakeError", "LazyEngines", "Waking"]

#: How long one ``/health`` probe of an engine may take.
PROBE_TIMEOUT_S = 5.0
#: Gap between ``/health`` probes while a woken engine loads.
WAKE_POLL_S = 1.0
#: A queued stop still not done after this long is reported and tried again.
STOP_WARN_S = 300.0


class EngineWakeError(EngineError):
    """A lazy engine could not be brought up for this call. Answered as 503."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503)


class LazyEngines:
    def __init__(self, settings: Settings, registry: Callable[[], Any], manager: Any,
                 activity: EngineActivity, leases: Any = None, *,
                 is_active: Callable[[str], bool | None] | None = None,
                 start_unit: Callable[[str], units.RestartResult] = units.start_unit,
                 stop_unit: Callable[[str], units.RestartResult] | None = None,
                 probe: Callable[[str], str] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.settings = settings
        self._registry = registry
        self.manager = manager
        self.activity = activity
        self.leases = leases
        self.is_active = is_active or unit_running
        self.start_unit = start_unit
        # Queued, not waited for: see units.stop_unit and _confirm_stops.
        self.stop_unit = stop_unit or functools.partial(units.stop_unit, block=False)
        #: engine -> (unit, when the stop was queued); confirmed by a later sweep.
        self._stopping: dict[str, tuple[str, float]] = {}
        self.probe = probe or _probe
        self.clock = clock
        #: Held across "is it running" in wake and across "in flight? stop" in the
        #: sweep; a threading lock because the sweep runs in a worker thread.
        self._gate = threading.Lock()
        self._waking: dict[str, asyncio.Lock] = {}

    # ── which engines ────────────────────────────────────────────────────────
    def spec(self, engine: str) -> ModelSpec | None:
        """The registry entry that makes ``engine`` lazy, or None.

        Only an entry whose id *is* the engine name counts: ``party`` is both. A
        kraken model with ``residency: lazy`` describes that model inside the
        kraken service, not the ``atr-kraken`` unit.
        """
        registry = self._registry()
        spec = registry.get(engine) if registry is not None else None
        if spec is None or spec.engine != engine or spec.residency != "lazy":
            return None
        return spec

    def is_lazy(self, engine: str) -> bool:
        return self.spec(engine) is not None

    def is_lazy_unit(self, unit: str) -> bool:
        engines = self.settings.engine_urls()
        return any(units.unit_of(name, engines) == unit and self.is_lazy(name)
                   for name in engines)

    def _card(self, spec: ModelSpec) -> int:
        return spec.gpu_affinity if spec.gpu_affinity is not None else self.settings.engine_gpu

    # ── wake ─────────────────────────────────────────────────────────────────
    def _running(self, unit: str) -> bool | None:
        with self._gate:
            return self.is_active(unit)

    async def wake(self, engine: str) -> None:
        """Make sure a lazy ``engine`` runs before a call goes to it."""
        spec = self.spec(engine)
        if spec is None:
            return
        engines = self.settings.engine_urls()
        unit = units.unit_of(engine, engines)
        if unit is None:
            return
        lock = self._waking.setdefault(engine, asyncio.Lock())
        async with lock:
            running = await asyncio.to_thread(self._running, unit)
            if running is not False:       # running, or systemd cannot say
                return
            card = self._card(spec)
            self._refuse_if_leased(engine, card)
            began = self.clock()
            evicted = await asyncio.to_thread(self._make_room, spec, card)
            result = await asyncio.to_thread(self.start_unit, unit)
            if not result.ok:
                raise EngineWakeError(
                    f"{engine} is lazy and was down; starting {unit} failed: "
                    f"{result.detail or 'no detail'}")
            # A stop the sweep queued is overtaken by this start; systemd runs the
            # start once the stop is through.
            self._stopping.pop(engine, None)
            await self._await_health(engine, engines[engine], unit)
            logger.info("lazy engine woken: {} ({}) in {:.0f}s{}", engine, unit,
                        self.clock() - began,
                        f", evicted {', '.join(evicted)}" if evicted else "")

    def _refuse_if_leased(self, engine: str, card: int) -> None:
        lease = self.leases.on_card(card) if self.leases is not None else None
        if lease is not None and lease.state == "held":
            until = time.strftime("%H:%M:%S", time.localtime(lease.expires_at))
            raise EngineWakeError(
                f"{engine} is lazy and down, and card {card} is leased to {lease.model} "
                f"({lease.holder or 'unknown'}) until {until}; not starting it into "
                "that room")

    def _make_room(self, spec: ModelSpec, card: int) -> list[str]:
        """Evict lazy vLLM models the engine needs gone, or refuse with 503."""
        if self.manager is None or card != self.settings.vllm_gpu:
            return []
        try:
            return self.manager.make_room_for_engine(spec)
        except ManagerError as exc:
            raise EngineWakeError(f"{spec.id} is lazy and down, and does not fit: {exc}") from exc

    async def _await_health(self, engine: str, url: str, unit: str) -> None:
        deadline = self.clock() + self.settings.engine_wake_timeout_s
        while True:
            state = await asyncio.to_thread(self.probe, url)
            if state in ("up", "busy"):
                return
            if self.clock() >= deadline:
                raise EngineWakeError(
                    f"{unit} was started for {engine}; it did not answer /health within "
                    f"{self.settings.engine_wake_timeout_s:.0f}s")
            await asyncio.sleep(WAKE_POLL_S)

    # ── sweep ────────────────────────────────────────────────────────────────
    def sweep(self) -> list[str]:
        """Stop each lazy engine idle for ``engine_unload_idle_s``. Returns the stopped units."""
        stopped = []
        engines = self.settings.engine_urls()
        self._confirm_stops()
        for engine, url in sorted(engines.items()):
            if not self.is_lazy(engine) or engine in self._stopping:
                continue
            unit = units.unit_of(engine, engines)
            if unit is None or not self._idle(engine):
                continue
            lock = self._waking.get(engine)
            if lock is not None and lock.locked():
                continue                   # a wake is under way
            if self.is_active(unit) is not True:
                continue
            if self.probe(url) == "busy":  # someone reads with it past this gateway
                continue
            with self._gate:
                if not self._idle(engine):
                    continue
                result = self.stop_unit(unit)
            if result.ok:
                logger.info("lazy engine stopping: {} ({}) after {:.0f}s idle", engine, unit,
                            self.activity.idle_s(engine))
                self._stopping[engine] = (unit, self.clock())
                stopped.append(unit)
            else:
                logger.warning("lazy engine {}: stopping {} failed: {}", engine, unit,
                               result.detail or "no detail")
        return stopped

    def _confirm_stops(self) -> None:
        """Say when a queued stop has taken effect, or that it has not yet.

        A unit in its startup hook stops only once that hook is done (party: 78 s
        on 15.12.2026), so the stop is queued with ``--no-block`` and its outcome
        read here, on the next ticks.
        """
        for engine, (unit, since) in list(self._stopping.items()):
            state = self.is_active(unit)
            waited = self.clock() - since
            if state is False:
                logger.info("lazy engine unloaded: {} ({}), {:.0f}s after the stop", engine,
                            unit, waited)
            elif state is None:
                logger.warning("lazy engine {}: whether {} stopped cannot be read", engine, unit)
            elif waited > STOP_WARN_S:
                logger.warning("lazy engine {}: {} still running {:.0f}s after the stop was "
                               "queued; `journalctl --user -u {}`", engine, unit, waited, unit)
                del self._stopping[engine]         # the next sweep tries again
                continue
            else:
                continue                            # still stopping, ask again next tick
            del self._stopping[engine]

    def _idle(self, engine: str) -> bool:
        return (self.activity.in_flight(engine) == 0
                and self.activity.idle_s(engine) >= self.settings.engine_unload_idle_s)

    # ── headroom leases ──────────────────────────────────────────────────────
    def restore_unit(self, unit: str) -> units.RestartResult:
        """What a lease's end does to a unit: start it, unless it is lazy.

        A lazy engine comes back with its next call. Started here, it would load
        14.6 GB for nobody, and the sweep would stop it again five minutes later.
        """
        if self.is_lazy_unit(unit):
            logger.info("headroom: {} is lazy; left down until its next call", unit)
            return units.RestartResult(ok=True, detail="lazy: starts on its next call")
        return self.start_unit(unit)


class Waking:
    """An engine client whose calls wake a lazy engine first.

    Wrapped *inside* ``Tracked``, so the call is counted in flight before
    ``wake`` looks at the unit; see the module docstring.
    """

    def __init__(self, client: Any, engine: str, lazy: LazyEngines) -> None:
        self._client, self._engine, self._lazy = client, engine, lazy

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if not inspect.iscoroutinefunction(attr):
            return attr

        @functools.wraps(attr)
        async def woken(*args, **kwargs):
            await self._lazy.wake(self._engine)
            return await attr(*args, **kwargs)
        return woken


def unit_running(unit: str) -> bool | None:
    """``units.is_active``, except that a unit systemd does not know is None.

    ``is-active`` says ``inactive`` for a unit that does not exist as well as for
    one that is stopped. Only the second is ours to start: on a box (or a CI
    runner) without ``atr-party.service`` the call must go out as it always did.
    """
    state = units.is_active(unit)
    if state is False:
        code, out = units.run_systemctl("show", "-p", "LoadState", "--value", unit)
        if code != 0 or out.strip().splitlines()[-1:] != ["loaded"]:
            return None
    return state


def _probe(url: str) -> str:
    """``up``, ``busy`` (#149: the connection was accepted, no answer in time) or ``down``."""
    try:
        r = httpx.get(f"{url}/health", timeout=PROBE_TIMEOUT_S)
    except httpx.ReadTimeout:
        return "busy"
    except Exception:  # noqa: BLE001 - refused, reset, DNS: all mean "not there"
        return "down"
    return "up" if r.status_code < 500 else "down"
