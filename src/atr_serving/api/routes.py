"""Public API routes.

- /health, /models, /gpu (meta)
- /segment, /recognize, /ocr (recognition; kraken + vLLM wired)
- /v1/chat/completions (OpenAI-compatible passthrough to a resident vLLM model)
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import time

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from loguru import logger
from starlette.concurrency import run_in_threadpool

from atr_serving import __version__
from atr_serving import gpu as gpu_probe
from atr_serving.api.auth import require_api_key
from atr_serving.api.schemas import (
    FreedEngine,
    HeadroomLeaseResponse,
    ManagerEviction,
    HeadroomLeasesResponse,
    HeadroomRenew,
    HeadroomRequest,
    EngineInfo,
    EngineResidencyResponse,
    EngineRestartResponse,
    EnginesResponse,
    EngineStatus,
    HealthResponse,
    Line,
    ModelInfo,
    ModelsResponse,
    OcrResponse,
    RecognitionResult,
    SecondOpinion,
    SegmentResponse,
)
from atr_serving.clients import EngineError, get_engine_client, get_kraken_client, get_vllm_client
from atr_serving.image_io import validate_format
from atr_serving.config import Settings
from atr_serving.contracts import DecoderLm
from atr_serving.manager import (GpuBusyError, ManagerError, served_hf_revision, vllm_pids,
                                 vram_budget)
from atr_serving.pipeline import (
    generation_budget, recognize_lines, recognize_page_vllm, visual_budget,
)
from atr_serving.registry import ModelSpec, Registry
from atr_serving.segcache import segmentation_id
from atr_serving.seam import PROMOTION_GATE_HEADER
from atr_serving import discoveries
from atr_serving import units
from atr_serving.engine_activity import EngineActivity, Tracked
from atr_serving.lazy_engines import EngineWakeError, Waking
from atr_serving import headroom as hr
from atr_serving.manager import MIN_HEADROOM, RESERVE_MB, measured_minimum_mb

router = APIRouter()


def _registry(request: Request) -> Registry:
    # With a shared registry (#138) this is where a new registration is noticed:
    # every route that resolves a model comes through here. The poll is a clock
    # read unless a look is due, and the look runs off the request.
    watch = getattr(request.app.state, "registry_watch", None)
    if watch is not None:
        watch.poll(request.app.state)
    return request.app.state.registry


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _activity(request: Request) -> EngineActivity:
    activity = getattr(request.app.state, "engine_activity", None)
    if activity is None:                     # an app built without one (tests)
        activity = request.app.state.engine_activity = EngineActivity()
    return activity


def _kraken_client(request: Request):
    """Resolve the kraken engine client (overridable on app.state for tests).

    Counted on the engine activity (#178): an engine that is reading is never
    unloaded, and this is where the gateway knows it is.
    """
    client = getattr(request.app.state, "kraken_client", None)
    client = client if client is not None else get_kraken_client(_settings(request))
    return Tracked(client, "kraken", _activity(request))


def _manager(request: Request):
    return request.app.state.model_manager


def _vllm_client(request: Request, port: int):
    """Resolve a vLLM client for ``port`` (overridable on app.state for tests)."""
    client = getattr(request.app.state, "vllm_client", None)
    return client if client is not None else get_vllm_client(port)


def _engine_client(request: Request, engine: str):
    """Resolve a generic engine client (trocr/party); overridable for tests via
    ``app.state.engine_clients[engine]``."""
    overrides = getattr(request.app.state, "engine_clients", None)
    if overrides and engine in overrides:
        client = overrides[engine]
    else:
        client = get_engine_client(engine, _settings(request))
    # Waking inside Tracked: the call is in flight before the unit is looked at,
    # so the idle sweep cannot stop a lazy engine under it (#298).
    lazy = getattr(request.app.state, "lazy_engines", None)
    if lazy is not None:
        client = Waking(client, engine, lazy)
    return Tracked(client, engine, _activity(request))


def _count(request: Request, model: str) -> None:
    """One call for *model* on the power meter (#240); nothing when it is off."""
    meter = getattr(request.app.state, "power", None)
    if meter is not None:
        meter.count(model)


def _segcache(request: Request):
    """The process's segmentation cache, or ``None`` when sharing is off.

    ``None`` rather than a disabled cache object, so the pipeline's "segment
    every time" path is the same code an old deployment and a test take — one
    behaviour fewer to reason about.
    """
    cache = getattr(request.app.state, "segcache", None)
    if cache is None or getattr(cache, "max_entries", 0) <= 0:
        return None
    return cache


def _kraken_ref(spec, model: str) -> str:
    """What the kraken engine is asked to load: weights on this box first (a
    trained model has no DOI, #36), then the Zenodo DOI, then the hub repo — a
    model published on Hugging Face only (dh-unibe's kraken models, #903). A
    model not in the registry is a raw reference the caller passed, verbatim."""
    if spec is None:
        return model
    return spec.local_path or spec.zenodo_id or spec.hf_repo or spec.id


def _parse_lines(lines: str | None) -> list[Line] | None:
    if not lines:
        return None
    try:
        return [Line(**ln) for ln in json.loads(lines)]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid lines JSON: {exc}") from exc


async def _recognize_trocr_page(request: Request, raw: bytes, filename: str,
                                ctype: str, model: str, trocr_ref: str,
                                given: list[Line] | None = None) -> RecognitionResult:
    """Full-page TrOCR (#25): TrOCR is line-level, so the gateway auto-segments —
    kraken baseline segmentation → per-line crops → TrOCR per line → reassembled
    top-to-bottom. Shared by /recognize and the /ocr convenience alias.

    ``given`` lines (``/recognize``'s ``lines``) are read instead of segmenting,
    as kraken reads them (agentic_historian#903)."""
    tro = _engine_client(request, "trocr")

    async def _trocr_line(line_img: bytes, line_ct: str) -> tuple[str, float | None]:
        res = await tro.recognize(line_img, "line.png", line_ct, model=trocr_ref)
        return res.text, res.confidence

    return await recognize_lines(
        raw, filename, ctype, model, "trocr", _kraken_client(request), _trocr_line,
        concurrency=_settings(request).line_concurrency,
        segcache=_segcache(request),
        given=given,
    )


#: How long an engine's own /health may take before the probe gives up.
HEALTH_PROBE_TIMEOUT_S = 5.0


async def _probe_engine(client: httpx.AsyncClient, name: str, url: str) -> EngineStatus:
    """One engine's /health, telling **busy** from **down** (#149).

    A read timeout means the engine accepted the connection and did not answer
    in time — the process is alive and working. On 17.09. party answered nothing
    for the length of each page it read (30-80 s), so every probe timed out and
    the gateway reported a working engine as ``reachable: false``. A refused or
    unanswered *connection* is the other case, and that one is down.
    """
    try:
        r = await client.get(f"{url}/health")
    except httpx.ReadTimeout:
        return EngineStatus(name=name, url=url, reachable=True, busy=True)
    except Exception:  # noqa: BLE001 - refused, reset, DNS: all mean "not there"
        return EngineStatus(name=name, url=url, reachable=False)
    return EngineStatus(name=name, url=url, reachable=r.status_code < 500)


@router.get("/health", response_model=HealthResponse, tags=["meta"])
async def health(request: Request) -> HealthResponse:
    registry = _registry(request)
    settings = _settings(request)
    # Probe each engine's /health in parallel; mark unreachable engines so
    # downstream consumers can plan around them instead of burning round-trips
    # on engines that are down (#30). vLLM instances are transient (one per
    # resident model) and are not probed here — they are tracked via
    # ``resident_model_ids()`` instead.
    async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
        async def _probe(name: str, url: str) -> EngineStatus:
            return await _probe_engine(client, name, url)

        # service_urls(), not engine_urls(): the trainer (:8204) is a service the
        # gateway fronts and #35 put it in /health on purpose. Training is
        # fire-and-forget, so "is atr-train up" is exactly the question /health
        # should answer — and it has a /health of its own to answer it. vLLM
        # instances are transient (one per resident model) and are tracked
        # through resident_model_ids() rather than probed.
        engine_urls = settings.service_urls()
        probe_tasks = [_probe(n, u) for n, u in engine_urls.items()]
        results = await asyncio.gather(*probe_tasks)
    lazy = getattr(request.app.state, "lazy_engines", None)
    if lazy is not None:
        results = [r.model_copy(update={"lazy": True}) if lazy.is_lazy(r.name) else r
                   for r in results]

    return HealthResponse(
        status="ok",
        version=__version__,
        model_count=len(registry),
        resident_models=_manager(request).resident_model_ids(),
        engines=list(results),
    )


#: How long to keep asking an engine's /health after a restart before reporting
#: what it says. Uvicorn is up in a second or two; a model cold start can take
#: longer than this, and that case is reported as ``reachable: false``, not as a
#: failed restart. Bounded well under the callers' own timeouts
#: (agentic_historian's atr_status.TIMEOUT_S is 30 s).
RESTART_VERIFY_S = 15.0
#: Gap between verification probes.
RESTART_POLL_S = 1.0


async def _verify_engine(name: str, url: str, *, deadline_s: float) -> bool | None:
    """Ask ``url``'s /health until it answers or the window closes.

    ``None`` would mean "not probed"; this function always probes, so it returns
    a bool. It is the route's job not to call it when there is nothing to verify.
    """
    end = time.monotonic() + deadline_s
    async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
        while True:
            status = await _probe_engine(client, name, url)
            # busy counts as up: it accepted the connection (#149).
            if status.reachable:
                return True
            if time.monotonic() >= end:
                return False
            await asyncio.sleep(RESTART_POLL_S)


@router.post(
    "/engines/{name}/restart",
    response_model=EngineRestartResponse,
    tags=["meta"],
    dependencies=[Depends(require_api_key)],
)
async def restart_engine(name: str, request: Request) -> EngineRestartResponse:
    """Restart one recognition engine's systemd unit (#209).

    Keyed, because ``:8200`` is reached from tei and from VPN clients
    (INFRASTRUCTURE.md §305) and an unkeyed route here would be a remote kill
    switch. The guards, in the order they run:

    * **the name must be an engine this gateway serves.** ``Settings.engine_urls()``
      is the allowlist, so ``gateway`` and ``train`` are 404 by construction and
      not by a blocklist someone must remember to extend. Restarting the gateway
      from a gateway request would cut off its own answer; the trainer has lived
      on asteraix since 16.09.2026 and a restart there belongs on that box.
    * **busy is not down (#149).** A read timeout means the engine accepted the
      connection and is working — on 17.09. party read pages for 30-80 s each
      and probed as unreachable throughout. Restarting on that signal would
      abort a live recognition mid-page, so a busy engine is refused with 409
      *before* anything is started.

    What comes back separates the two questions it can answer: ``restarted`` is
    ``systemctl``'s exit status, ``reachable`` is the engine's own ``/health``
    afterwards.
    """
    settings = _settings(request)
    engines = settings.engine_urls()
    unit = units.unit_of(name, engines)
    if unit is None:
        raise HTTPException(
            status_code=404,
            detail=f"{name!r} is not a recognition engine of this gateway; "
                   f"known: {', '.join(sorted(engines))}",
        )
    url = engines[name]

    async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
        before = await _probe_engine(client, name, url)
    if before.busy:
        raise HTTPException(
            status_code=409,
            detail=f"{name} is busy — it accepted the connection and is still "
                   f"working (#149). Restarting now would abort the page it is "
                   f"reading. Ask again once it answers /health.",
        )

    logger.info("restart requested for {} ({})", name, unit)
    result = await run_in_threadpool(units.restart_unit, unit)
    if not result.ok:
        raise HTTPException(status_code=502, detail=result.detail)

    reachable = await _verify_engine(name, url, deadline_s=RESTART_VERIFY_S)
    detail = (
        f"{name} answers /health again"
        if reachable
        else f"{unit} was restarted; {name} did not answer /health within "
             f"{RESTART_VERIFY_S:.0f}s — a model cold start can take longer"
    )
    logger.info("restart of {} done: reachable={}", name, reachable)
    return EngineRestartResponse(
        engine=name, unit=unit, restarted=True, reachable=reachable, detail=detail,
    )


# ── engine residency (#178) ─────────────────────────────────────────────────

def _unit_vram(cards, unit: str) -> int | None:
    """MiB the unit's processes hold over all cards; None when a row has no figure."""
    rows = [p for card in cards for p in card.processes if p.service == unit]
    if any(p.used_mib is None for p in rows):
        return None
    return sum(p.used_mib for p in rows)


def _read_cards():
    try:
        return gpu_probe.inspect()
    except Exception as exc:  # noqa: BLE001 — no nvidia-smi, a wedged driver
        logger.debug("engines: nvidia-smi not read: {}", exc)
        return None


def _engine_info(settings: Settings, activity: EngineActivity, name: str, unit: str,
                 cards) -> EngineInfo:
    in_flight = activity.in_flight(name)
    idle = activity.idle_s(name)
    resident = units.is_active(unit)
    if in_flight:
        reason = f"{in_flight} call(s) in flight"
    elif idle < settings.engine_unload_idle_s:
        reason = (f"last call ended {idle:.0f}s ago, under the "
                  f"{settings.engine_unload_idle_s:.0f}s it must be idle")
    elif resident is False:
        reason = "not running"
    else:
        reason = ""
    return EngineInfo(name=name, unit=unit, resident=resident,
                      vram_mb=None if cards is None else _unit_vram(cards, unit),
                      busy=bool(in_flight), idle_s=round(idle, 1),
                      evictable=not reason, reason=reason)


def _engine_or_404(request: Request, name: str) -> tuple[str, str]:
    """The engine's unit and URL. The allowlist is ``engine_urls()``: a name that
    is not one of this gateway's engines is refused before anything runs."""
    engines = _settings(request).engine_urls()
    unit = units.unit_of(name, engines)
    if unit is None:
        raise HTTPException(
            status_code=404,
            detail=f"{name!r} is not a recognition engine of this gateway; "
                   f"known: {', '.join(sorted(engines))}")
    return unit, engines[name]


def _who(request: Request) -> str:
    """Who asked, for the log: the peer, never the key."""
    return request.client.host if request.client else "unknown"


@router.get("/engines", response_model=EnginesResponse, tags=["meta"],
            dependencies=[Depends(require_api_key)])
async def list_engines(request: Request) -> EnginesResponse:
    """Each engine's unit, whether it runs, what it holds and whether it may go (#178)."""
    settings, activity = _settings(request), _activity(request)

    def read() -> list[EngineInfo]:
        cards = _read_cards()
        return [_engine_info(settings, activity, name, units.unit_of(name, settings.engine_urls()),
                             cards)
                for name in sorted(settings.engine_urls())]

    return EnginesResponse(engines=await run_in_threadpool(read),
                           unload_idle_s=settings.engine_unload_idle_s)


@router.post("/engines/{name}/unload", response_model=EngineResidencyResponse,
             tags=["meta"], dependencies=[Depends(require_api_key)])
async def unload_engine(name: str, request: Request) -> EngineResidencyResponse:
    """``systemctl --user stop`` one engine — only when nothing is reading with it.

    Refused with 409, before anything runs, when this gateway has a call to it
    in flight, when its last call ended less than ``engine_unload_idle_s`` ago,
    or when its own ``/health`` says it is busy (#149). Stopping an engine
    mid-page would look to its caller exactly like a crash of the gateway.
    Logged with the peer, the time and the MiB freed, so a missing engine later
    is not mistaken for a crash.
    """
    unit, url = _engine_or_404(request, name)
    settings, activity = _settings(request), _activity(request)
    cards = await run_in_threadpool(_read_cards)
    info = await run_in_threadpool(_engine_info, settings, activity, name, unit, cards)
    if info.busy or info.idle_s < settings.engine_unload_idle_s:
        raise HTTPException(status_code=409, detail=f"{name} is not idle: {info.reason}")
    async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
        probe = await _probe_engine(client, name, url)
    if probe.busy:
        raise HTTPException(status_code=409, detail=(
            f"{name} is busy: it accepted the connection and is still working (#149); "
            "unloading it now would abort the page it is reading"))

    result = await run_in_threadpool(units.stop_unit, unit)
    if not result.ok:
        raise HTTPException(status_code=502, detail=result.detail or f"stopping {unit} failed")
    after_cards = await run_in_threadpool(_read_cards)
    after = None if after_cards is None else _unit_vram(after_cards, unit)
    freed = (info.vram_mb - after) if info.vram_mb is not None and after is not None else None
    logger.info("engine unloaded: {} ({}) by {}; {} MiB before, {} after, {} freed",
                name, unit, _who(request), info.vram_mb, after, freed)
    return EngineResidencyResponse(engine=name, unit=unit, action="unload", ok=True,
                                   vram_before_mb=info.vram_mb, vram_after_mb=after,
                                   freed_mb=freed)


@router.post("/engines/{name}/load", response_model=EngineResidencyResponse,
             tags=["meta"], dependencies=[Depends(require_api_key)])
async def load_engine(name: str, request: Request) -> EngineResidencyResponse:
    """``systemctl --user start`` one engine, then ask its ``/health`` (#178)."""
    unit, url = _engine_or_404(request, name)
    result = await run_in_threadpool(units.start_unit, unit)
    if not result.ok:
        raise HTTPException(status_code=502, detail=result.detail or f"starting {unit} failed")
    reachable = await _verify_engine(name, url, deadline_s=RESTART_VERIFY_S)
    logger.info("engine loaded: {} ({}) by {}; reachable={}", name, unit, _who(request), reachable)
    return EngineResidencyResponse(
        engine=name, unit=unit, action="load", ok=True, reachable=reachable,
        detail="" if reachable else
        f"{unit} was started; {name} did not answer /health within {RESTART_VERIFY_S:.0f}s")


# ── headroom leases (agentic_historian#473) ─────────────────────────────────

def _leases(request: Request) -> hr.LeaseBook:
    book = getattr(request.app.state, "headroom", None)
    if book is None:                       # an app built without one (tests)
        book = request.app.state.headroom = hr.LeaseBook(
            None, start_unit=units.start_unit)
    return book


def _lease_response(lease: hr.Lease, free_mib: int | None = None,
                    state: str | None = None) -> HeadroomLeaseResponse:
    return HeadroomLeaseResponse(
        lease_id=lease.id, card=lease.card, model=lease.model,
        needed_mib=lease.needed_mib, free_mib=free_mib,
        freed=[FreedEngine(engine=f.engine, unit=f.unit, mib=f.mib) for f in lease.freed],
        expires_at=lease.expires_at, ttl_s=lease.ttl_s, state=state or lease.state,
        holder=lease.holder, pending=list(lease.pending), last_error=lease.last_error)


def _ttl(settings: Settings, asked: float | None) -> float:
    return max(60.0, min(asked or settings.headroom_ttl_s, settings.headroom_max_ttl_s))


def _gone_or_404(book: hr.LeaseBook, lease_id: str) -> HTTPException:
    why = book.ended(lease_id)
    if why:
        return HTTPException(status_code=410, detail=f"lease {lease_id} has ended ({why}); "
                                                     "what it freed is being or was restored")
    return HTTPException(status_code=404, detail=f"no lease {lease_id}")


@router.get("/headroom", response_model=HeadroomLeasesResponse, tags=["meta"],
            dependencies=[Depends(require_api_key)])
async def list_leases(request: Request) -> HeadroomLeasesResponse:
    """The leases this gateway holds, and what each will load back."""
    return HeadroomLeasesResponse(leases=[_lease_response(lease)
                                          for lease in _leases(request).all()])


@router.post("/headroom", response_model=HeadroomLeaseResponse, tags=["meta"],
             dependencies=[Depends(require_api_key)])
async def take_headroom(body: HeadroomRequest, request: Request) -> HeadroomLeaseResponse:
    """Free ``body.model``'s card of our own idle engines until it fits, under a lease.

    Only ``atr-*`` engines of this gateway, on that card, idle and not busy, are
    candidates — the rule of ``/engines/{name}/unload`` (#178). Longest idle first,
    and only as many as needed. When even all of them would not make room, nothing
    is unloaded and 409 names the shortfall: a half-cleared card helps nobody.
    One lease per card; a second is 409 with the holder. When the model fits
    already, the answer is ``lease_id: null`` and nothing is touched; with
    ``dry_run`` the answer says what would be freed, and nothing is touched either.
    """
    settings, activity, book = _settings(request), _activity(request), _leases(request)
    spec = _registry(request).get(body.model)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"unknown model {body.model!r}")
    if not spec.vram_mb:
        raise HTTPException(status_code=422, detail=(
            f"{body.model} declares no vram_mb; how much room it needs is unknown, "
            "and freeing the card on a guess is not what a lease is for"))
    card_index = spec.gpu_affinity if spec.gpu_affinity is not None else settings.vllm_gpu
    need = hr.needed_mib(spec.vram_mb, min_headroom=MIN_HEADROOM, reserve_mb=RESERVE_MB,
                         measured_mb=measured_minimum_mb(spec, settings))
    await run_in_threadpool(book.reap)
    held = book.on_card(card_index)
    if held is not None:
        raise HTTPException(status_code=409, detail={
            "reason": f"card {card_index} is leased to {held.model} ({held.holder or 'unknown'}) "
                      f"until {time.strftime('%H:%M:%S', time.localtime(held.expires_at))}",
            "lease_id": held.id, "needed_mib": need})

    cards = await run_in_threadpool(_read_cards)
    if cards is None:
        raise HTTPException(status_code=503, detail="nvidia-smi could not be read; "
                                                    "nothing was unloaded")
    card = next((c for c in cards if c.index == card_index), None)
    if card is None:
        raise HTTPException(status_code=422, detail=f"no card {card_index} on this host")

    engines = settings.engine_urls()
    candidates, idle_ones = [], []
    for name in sorted(engines):
        unit = units.unit_of(name, engines)
        mib = sum(p.used_mib or 0 for p in card.processes if p.service == unit)
        if unit is None or mib <= 0:
            continue
        info = await run_in_threadpool(_engine_info, settings, activity, name, unit, cards)
        if info.evictable:
            idle_ones.append((name, unit, mib, info.idle_s))
    if idle_ones:
        async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
            probes = await asyncio.gather(*(_probe_engine(client, n, engines[n])
                                            for n, *_ in idle_ones))
        candidates = [hr.Candidate(engine=n, unit=u, mib=m, idle_s=i)
                      for (n, u, m, i), probe in zip(idle_ones, probes) if not probe.busy]

    free = card.memory_free_mib
    # The lazy vLLM models the launch evicts anyway (#248). The manager makes room
    # for a vLLM model on its card by evicting least recently used lazy models;
    # counting their memory as taken unloaded engines for room the launch was
    # about to make itself — or refused a model that evicting both would fit.
    manager = _manager(request)
    vllm_launch = (spec.engine == "vllm" and card_index == settings.vllm_gpu
                   and manager is not None)
    if vllm_launch and body.model in manager.resident_model_ids():
        return HeadroomLeaseResponse(lease_id=None, card=card_index, model=body.model,
                                     needed_mib=need, free_mib=free, state="resident")
    lazy = (await run_in_threadpool(manager.lazy_footprints, cards)) if vllm_launch else []
    lazy_mib = sum(mib for _, mib in lazy)

    chosen = hr.plan(need, free + lazy_mib, candidates)
    if not chosen.fits:
        theirs = sum(p.used_mib or 0 for p in card.processes
                     if not (p.service or "").startswith(units.UNIT_PREFIX))
        raise HTTPException(status_code=409, detail={
            "reason": f"{body.model} needs {need} MiB on card {card_index}; {free} free, "
                      f"{lazy_mib} in lazy vLLM models the launch would evict and "
                      f"{sum(c.mib for c in candidates)} in idle engines of ours — "
                      f"{chosen.shortfall_mib} MiB short. Nothing was unloaded.",
            "needed_mib": need, "free_mib": free, "shortfall_mib": chosen.shortfall_mib,
            "evictable": [{"engine": c.engine, "mib": c.mib} for c in candidates],
            "manager_evictable": [{"model": m, "mib": mib} for m, mib in lazy],
            "not_ours_mib": theirs})
    engines_mib = sum(c.mib for c in chosen.chosen)
    evicts = []
    if vllm_launch:
        # What the launch then evicts, with the engines gone — its own plan, not a copy.
        plan = await run_in_threadpool(manager.eviction_plan, spec, free + engines_mib, cards)
        evicts = [ManagerEviction(model=m, mib=mib) for m, mib in plan.victims]
    if not chosen.chosen:
        return HeadroomLeaseResponse(lease_id=None, card=card_index, model=body.model,
                                     needed_mib=need, free_mib=free, manager_evicts=evicts,
                                     state="fits")
    if body.dry_run:
        return HeadroomLeaseResponse(
            lease_id=None, card=card_index, model=body.model, needed_mib=need,
            free_mib=free, state="would-free", manager_evicts=evicts,
            freed=[FreedEngine(engine=c.engine, unit=c.unit, mib=c.mib) for c in chosen.chosen])

    stopped: list[hr.Freed] = []
    for cand in chosen.chosen:
        result = await run_in_threadpool(units.stop_unit, cand.unit)
        if not result.ok:
            for done in stopped:                     # all or nothing, also halfway
                await run_in_threadpool(units.start_unit, done.unit)
            raise HTTPException(status_code=502, detail=(
                f"stopping {cand.unit} failed ({result.detail}); the {len(stopped)} "
                "engine(s) already stopped were started again"))
        stopped.append(hr.Freed(engine=cand.engine, unit=cand.unit, mib=cand.mib))
    lease = book.add(card=card_index, model=body.model, needed=need, freed=stopped,
                     ttl_s=_ttl(settings, body.ttl_s), holder=body.holder or _who(request))
    after = await run_in_threadpool(_read_cards)
    free_after = next((c.memory_free_mib for c in after or [] if c.index == card_index), None)
    logger.info("headroom: lease {} for {} on card {} by {}: freed {} ({} MiB), {} MiB free, "
                "expires in {:.0f}s", lease.id, body.model, card_index, lease.holder,
                [f.engine for f in stopped], sum(f.mib for f in stopped), free_after,
                lease.ttl_s)
    response = _lease_response(lease, free_after)
    response.manager_evicts = evicts
    return response


@router.post("/headroom/{lease_id}/renew", response_model=HeadroomLeaseResponse,
             tags=["meta"], dependencies=[Depends(require_api_key)])
async def renew_headroom(lease_id: str, request: Request,
                         body: HeadroomRenew | None = None) -> HeadroomLeaseResponse:
    """The heartbeat: another ``ttl_s`` from now. 410 once the lease has ended."""
    book = _leases(request)
    lease = book.renew(lease_id, _ttl(_settings(request), body.ttl_s if body else None))
    if lease is None:
        raise _gone_or_404(book, lease_id)
    return _lease_response(lease)


@router.delete("/headroom/{lease_id}", response_model=HeadroomLeaseResponse,
               tags=["meta"], dependencies=[Depends(require_api_key)])
async def release_headroom(lease_id: str, request: Request) -> HeadroomLeaseResponse:
    """Give the card back now: start what the lease stopped. A unit that does not
    start keeps the lease in ``restoring`` and is retried on every tick."""
    book = _leases(request)
    lease = await run_in_threadpool(book.release, lease_id, f"released by {_who(request)}")
    if lease is None:
        raise _gone_or_404(book, lease_id)
    return _lease_response(lease, state="ended" if not lease.pending else "restoring")


# ── model discovery (#116) ──────────────────────────────────────────────────

#: The fields of a list row. The detail, under /discoveries/{key}, is the whole
#: entry; the list stays a summary so 200+ candidates are a few dozen KB, not the
#: 807 KB /train/jobs once was (#107).
DISCOVERY_SUMMARY = ("key", "source", "id", "verdict", "backend", "first_seen",
                     "last_seen", "at")


def _catalogue(request: Request) -> dict:
    try:
        return discoveries.load(_settings(request).discoveries_path)
    except discoveries.CatalogueError as exc:
        raise HTTPException(status_code=503, detail=f"the discovery catalogue is unreadable: {exc}")


def _entry_dict(entry) -> dict:
    out = {k: v for k, v in vars(entry).items() if v is not None}
    out["key"] = entry.key
    return out


@router.get("/discoveries", tags=["meta"], dependencies=[Depends(require_api_key)])
async def list_discoveries(request: Request, verdict: str | None = None,
                           backend: str | None = None, source: str | None = None,
                           since: str | None = None) -> dict:
    """The model candidates the weekly discovery found, and what was decided (#116).

    Read-only. Summary rows; the full entry is under ``/discoveries/{key}``.
    ``since`` (ISO date or time) keeps a candidate first seen, last seen or
    decided at or after it, so "3 new since Monday" needs no full fetch.
    Served from this checkout's catalogue: as fresh as its last ``git pull``.
    """
    if verdict is not None and verdict not in discoveries.VERDICTS:
        raise HTTPException(status_code=422, detail=f"verdict must be one of {discoveries.VERDICTS}")
    entries = list((await run_in_threadpool(_catalogue, request)).values())
    if verdict:
        entries = [e for e in entries if e.verdict == verdict]
    if backend:
        entries = [e for e in entries if e.backend == backend]
    if source:
        entries = [e for e in entries if e.source == source]
    if since:
        entries = [e for e in entries
                   if any(str(t) >= since for t in (e.first_seen, e.last_seen, e.at) if t)]
    rows = [{k: v for k, v in _entry_dict(e).items() if k in DISCOVERY_SUMMARY}
            for e in sorted(entries, key=lambda e: e.key)]
    counts = {v: sum(1 for e in entries if e.verdict == v) for v in discoveries.VERDICTS}
    return {"count": len(rows), "counts": counts, "candidates": rows}


@router.get("/discoveries/{key:path}", tags=["meta"], dependencies=[Depends(require_api_key)])
async def get_discovery(key: str, request: Request) -> dict:
    """One candidate in full, by its key (``hf:OWNER/MODEL``, ``zenodo:ID``)."""
    entry = (await run_in_threadpool(_catalogue, request)).get(key)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"no candidate {key!r} in the catalogue")
    return _entry_dict(entry)


@router.get(
    "/models",
    response_model=ModelsResponse,
    tags=["meta"],
    dependencies=[Depends(require_api_key)],
)
async def list_models(request: Request) -> ModelsResponse:
    registry = _registry(request)
    manager = _manager(request)
    settings = _settings(request)
    resident = set(manager.resident_model_ids())
    recorded = getattr(manager, "hf_revision", None)

    def _revision(spec: ModelSpec):
        # A resident model reports what it loaded, read at its launch; anything
        # else what the cache would load now, marked as such (#200).
        if spec.id in resident:
            return recorded(spec.id) if recorded else None
        return served_hf_revision(spec, settings, loaded=False)

    # `enabled: false` means "registered, not servable on this host" (#30/#36), and
    # until now only the overlay honoured it — the tracked registry's entries were
    # listed regardless. tests/test_api.py has asserted the absence of disabled
    # entries in this response since #30, but it was asserting a property of
    # config/models.yaml rather than of this code: nothing filtered, and no tracked
    # entry happened to be disabled. The first one that is (the qwen3.5 pair, which
    # this host's vLLM cannot load at all) would have been advertised to every
    # consumer, each of whom would have spent a request discovering it cannot run.
    return ModelsResponse(
        models=[
            ModelInfo(**spec.model_dump(), resident=spec.id in resident,
                      hf_revision=_revision(spec))
            for spec in registry.all() if spec.enabled
        ]
    )


@router.get("/gpu", tags=["meta"], dependencies=[Depends(require_api_key)])
async def gpu(request: Request) -> dict:
    """This box's cards, and what holds memory on them.

    /train/gpu answers for the trainer's cards since #137 — right for its
    question (why is a job waiting?), and since 16.09.2026 those are asteraix's.
    Whoever read this box's load there (the vLLM budget, the neighbours' RAG
    service on card 0) lost it; this is where it is now (#139).

    The rows have the shape of the trainer's ``GET /gpu``, so the bot's
    ``/atr_gpu`` formats both boxes alike, with three differences:

    - no job attribution: nothing trains here, so ``registered`` is always
      false, and ``job_attribution_available``/``known_job_pids`` are absent
      rather than false — a reader takes false to mean "trainer unreachable".
    - ``unaccounted_mib`` is therefore what is not ``own_service``. That
      includes the neighbours' gunicorn workers (10392 MiB on card 0,
      16.09.): memory we cannot have. It is not an alarm — their rows carry
      ``service: gunicorn.service``, which a reader classifies as foreign; only
      an orphan or a row without a unit is unexplained.
    - ``vllm`` says which of our rows are the gateway's own vLLM children and
      which are engines: both run in ``atr-*`` units, and on 16.09. the child
      serving qwen3vl-german-xix-v1 (12000 MiB in the registry) held 16584 MiB
      beside 15830 MiB of engines. ``pids`` are the rows descending from this
      gateway, ``residents`` what they serve, ``budget_mb`` the resident budget
      as it would be computed for the next launch.
    """
    settings = _settings(request)
    registry = _registry(request)
    residents = []
    for model_id in _manager(request).resident_model_ids():
        spec = registry.get(model_id)       # None: reloaded out of the registry
        residents.append({"id": model_id,
                          "vram_mb": spec.vram_mb if spec else None,
                          "residency": spec.residency if spec else None})

    def read() -> dict:
        # nvidia-smi plus /proc for every row: seconds on a wedged driver, so
        # never on the event loop.
        cards = gpu_probe.inspect()
        budget = vram_budget(settings, cards)
        return {
            "host": socket.gethostname(),
            "cards": gpu_probe.as_rows(cards),
            "vllm": {
                "gpu": settings.vllm_gpu,
                "service": gpu_probe.service_of(os.getpid()),
                "pids": vllm_pids(cards),
                "residents": residents,
                "budget_mb": budget.mb,
                "budget": budget.reason,
            },
        }

    try:
        return await run_in_threadpool(read)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — a wedged driver, a timeout
        raise HTTPException(
            status_code=502,
            detail=f"nvidia-smi failed: {type(exc).__name__}: {exc}") from exc


@router.get("/gpu/energy", tags=["meta"], dependencies=[Depends(require_api_key)])
async def gpu_energy(request: Request, model: str | None = None) -> dict:
    """The power meter's counters: watt-hours per card since the gateway started (#240).

    A meter, not a report: read it before and after a batch and subtract. With
    ``model``, the answer also says which card that model's calls draw on, so
    the caller knows which counter is its own. The counters say how much of
    the window was watched (``measured_s``/``gap_s``) and what else used the
    card (``requests`` per model, ``foreign_seen``); calling the difference
    *shared* or not is the caller's job, from those.
    """
    meter = getattr(request.app.state, "power", None)
    if meter is None:
        raise HTTPException(status_code=503, detail="the power meter is off (power_sample_s = 0)")
    out = meter.snapshot()
    if model is not None:
        settings = _settings(request)
        spec = _registry(request).get(model)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"unknown model {model!r}")
        if spec.gpu_affinity is not None:
            card = spec.gpu_affinity
        else:
            card = settings.vllm_gpu if spec.engine == "vllm" else settings.engine_gpu
        out["model"] = {"id": model, "engine": spec.engine, "card": card}
    return out


# ── recognition endpoints ───────────────────────────────────────────────────
def _resolve_spec(request: Request, model: str) -> tuple[str, ModelSpec | None]:
    """Return (engine, spec). Unknown models default to the kraken engine (the
    legacy client passes raw Zenodo ids not all enumerated in the registry)."""
    spec = _registry(request).get(model)
    return (spec.engine if spec else "kraken"), spec


# A raw kraken model reference the legacy client may pass without it being
# enumerated in the registry: a Zenodo DOI ("10.5281/zenodo.7516057") or a bare
# Zenodo record id. Anything else that isn't registered is a typo/bad id.
_RAW_KRAKEN_REF = re.compile(r"^(10\.\d{4,9}/\S+|\d{6,})$")


def _resolve_spec_strict(request: Request, model: str) -> tuple[str, ModelSpec | None]:
    """Like :func:`_resolve_spec`, but **fails loudly** on a model the gateway
    cannot run (#21).

    A registered id resolves normally. An *unregistered* id is accepted only when
    it looks like a raw kraken ref (Zenodo DOI / bare record id). Anything else
    raises 404 naming the model and listing the known ids — instead of silently
    routing to kraken and returning ``200 {"text": ""}``, which downstream reads
    as a real (empty) transcription.
    """
    spec = _registry(request).get(model)
    if spec is None:
        candidate = _awaiting_the_gate(request, model)
        if candidate is not None:
            return candidate.engine, candidate
    if spec is not None and not spec.enabled:
        # Registered, and known not to run here. Refusing now — with the reason —
        # beats launching an engine that will fail: the caller gets a 404 it can
        # act on instead of a 502 it has to interpret, and a batch runner can
        # abandon the model on its first page rather than on its five hundredth.
        why = spec.disabled_reason or (
            "no reason is recorded, which means the ordinary one: it is registered "
            "and has not yet been proven to run here"
        )
        raise HTTPException(
            status_code=404,
            detail=(f"model {model!r} is registered but not servable on this host "
                    f"(enabled: false in the registry): {why} "
                    f"GET /models lists what this host can run."),
        )
    if spec is not None:
        return spec.engine, spec
    if model and _RAW_KRAKEN_REF.match(model):
        return "kraken", None
    known = sorted(m.id for m in _registry(request).all())
    raise HTTPException(
        status_code=404,
        detail=(f"unknown model {model!r}. Pass a registered id (see GET /models) "
                f"or a raw Zenodo ref (10.xxxx/zenodo.NNNN). Known ids: {known}"),
    )


def _awaiting_the_gate(request: Request, model: str) -> ModelSpec | None:
    """The trained registration the promotion gate is testing, or None.

    The gate proves a model can be served by serving one page through this
    route, while the model is still ``enabled: false`` — so a disabled trained
    registration has to be resolvable for that one request, and only for it.
    Everyone else keeps getting the 404 below, and GET /models is unchanged.
    Only with the shared registry on (#138): off, nothing here changes.
    """
    if request.headers.get(PROMOTION_GATE_HEADER) != "1":
        return None
    watch = getattr(request.app.state, "registry_watch", None)
    candidate = watch.candidate(model) if watch is not None else None
    if candidate is not None:
        logger.info("Promotion gate: serving {} before it is enabled", model)
    return candidate


async def _ensure_vllm_port(request: Request, model: str) -> int:
    """Make a vLLM model resident (may launch/evict) and return its port."""
    try:
        return await run_in_threadpool(_manager(request).ensure_resident, model)
    except GpuBusyError as exc:
        # 503, not 502: nothing is broken. The card is full of things this
        # gateway cannot evict, and the same request can work once it is not.
        raise HTTPException(status_code=503, detail=str(exc),
                            headers={"Retry-After": "300"}) from exc
    except ManagerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post(
    "/segment",
    response_model=SegmentResponse,
    tags=["recognition"],
    dependencies=[Depends(require_api_key)],
)
async def segment(
    request: Request,
    image: UploadFile = File(...),
    mode: str = Form("baseline"),
    seg_mode: str | None = Form(None),  # legacy alias used by KrakenHTTPClient
) -> SegmentResponse:
    _count(request, f"segment:{seg_mode or mode}")
    raw = await image.read()
    filename = image.filename or "image"
    ctype = image.content_type or "application/octet-stream"
    how = seg_mode or mode
    cache = _segcache(request)
    try:
        if cache is None:
            found = await _kraken_client(request).segment(raw, filename, ctype, mode=how)
        else:
            # Shared with the line pipeline, both ways: a caller that segments
            # here and then asks for a line-level reading pays for one
            # segmentation, and the reading carries the id this answer reports.
            found = await cache.get(
                raw, how,
                lambda: _kraken_client(request).segment(raw, filename, ctype, mode=how))
    except EngineError as exc:
        raise _engine_http_error(exc) from exc
    # Filled in here rather than by the engine: the id is the gateway's statement
    # that two readings sat on the same lines, and the engine answering /segment
    # knows nothing about the other readings.
    return found.model_copy(update={"segmentation_id": segmentation_id(found)})


#: An engine's 4xx that must NOT reach the caller as itself. Authentication
#: between the gateway and an engine on 127.0.0.1 is the deployment's business;
#: a 401 or 403 arriving at a client means "your API key is wrong", which would
#: be a false accusation and send them to fix the one thing that is fine. A
#: broken deployment is genuinely "the service behind me is unwell" — 502.
_ENGINE_AUTH_STATUSES = frozenset({401, 403, 407})


def _engine_http_error(exc: EngineError) -> HTTPException:
    """An engine failure as the status the caller should act on (#174).

    Every engine failure used to be a 502, and 502 means "try again". kraken
    answered 400 to a PDF — correctly, it is not an image — the gateway said 502,
    and the batch retried it twice with backoff before counting it as a failed
    page against the model. Eleven times in one run, none of them a page.

    So: the engine answered with a 4xx, the caller gets a 4xx, because the
    request is what is wrong and repeating it cannot help. The engine answered
    5xx, or never answered at all, and it stays a 502 — that is what a 502 is
    for.
    """
    if isinstance(exc, EngineWakeError):
        # A lazy engine that could not come up (#298): the card is full or
        # leased. 503 like a vLLM launch into a full card, not "engine broken".
        return HTTPException(status_code=503, detail=str(exc))
    status = exc.status_code
    if status is not None and 400 <= status < 500 and status not in _ENGINE_AUTH_STATUSES:
        return HTTPException(status_code=status, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


def _require_image(raw: bytes, filename: str) -> None:
    """Refuse anything that is not an image, before an engine is asked (#174).

    The magic bytes, not the extension and not the content type: the eleven
    failures of 2026-09-21 were PDFs that a corpus walk had listed as pages, and
    they arrived with whatever the uploader happened to say.

    415 rather than 400, because the request is well-formed and the *medium* is
    the problem, and a caller can tell those apart without reading prose.

    ``validate_format`` raises the **builtin** ``ValueError``. There is no symbol
    called ``ValueError`` in :mod:`atr_serving.image_io` to import, and trying to
    import one makes this module unimportable — which stops the application from
    starting at all. It is caught here, not imported.
    """
    try:
        validate_format(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=415,
            detail=(f"{filename}: not an image the gateway can read. {exc} "
                    "A PDF is a container of pages, not a page — render it to "
                    "images before sending it."),
        ) from exc


#: What the ``second_opinion`` form field accepts (#265). One engine for now; a
#: name rather than a boolean so a second one does not need a second field.
SECOND_OPINION_ENGINES = ("party",)


def _wants_second_opinion(value: str | None) -> bool:
    """Whether this request asked for a second opinion (#265).

    Off unless asked. Party read every image alongside the requested engine
    until 12.11.2026, and from 01.11. to 12.11. 1,463 of its 1,550 readings
    (94 %) arrived after the grace period and were dropped — while each of
    those pages held its finished answer for the full 30 s. On a 2,047-page
    batch that was most of the wall time. No caller read the field; the batch
    runner stored it. So the cost now falls on whoever asks for it.

    An unknown value is a 422, not a silent "no": a caller who misspelled
    ``party`` would otherwise wait for a reading that never comes.
    """
    if value is None or not value.strip():
        return False
    name = value.strip().lower()
    if name in SECOND_OPINION_ENGINES:
        return True
    raise HTTPException(
        status_code=422,
        detail=(f"second_opinion={value!r}: the gateway offers "
                f"{', '.join(SECOND_OPINION_ENGINES)} (or leave it out)"),
    )


#: What the ``decoder`` form field accepts (#309).
DECODERS = ("greedy", "lm")

_DECODER_FIELD = (
    "'lm' to have a kraken model read with the character language model registered "
    "for it (decoder_lm in GET /models); off unless asked (#309)")


def _decoder_lm(value: str | None, model: str, engine: str, spec: ModelSpec | None) -> DecoderLm | None:
    """The language model this request asked to be read with, or None.

    Off unless asked. A model without one is a 422 and never a reading without:
    a caller who asked would otherwise take the one for the other.
    """
    name = (value or "").strip().lower()
    if name in ("", "greedy"):
        return None
    if name not in DECODERS:
        raise HTTPException(
            status_code=422,
            detail=f"decoder={value!r}: the gateway offers {', '.join(DECODERS)} (or leave it out)")
    if engine != "kraken" or spec is None or spec.decoder_lm is None:
        raise HTTPException(
            status_code=422,
            detail=(f"decoder=lm: no language model is registered for {model!r}. Models that have "
                    "one carry decoder_lm in GET /models."))
    return spec.decoder_lm


async def _party_second_opinion(request: Request, engine: str, raw: bytes,
                                filename: str, ctype: str,
                                wanted: bool = False) -> SecondOpinion | None:
    """Party's reading of the same image, for attaching to another engine's result.

    Returns None — not an error — in the two cases where a second opinion is
    meaningless: nobody asked for one (``wanted``, #265), or party *is* the
    engine that was asked for. Asked for while the gateway's switch is off, it
    returns the reason instead, so the caller does not read the absence as
    "party saw nothing".

    **Never raises.** Party is an addition to the answer; if it fails, the caller
    still gets the transcription it requested and the reason the extra one is
    missing. Raising here would turn a working recognition into a 502.
    """
    if not wanted or engine == "party":
        return None
    if not _settings(request).party_second_opinion:
        return SecondOpinion(
            engine="party", model="party",
            error="switched off on this gateway (ATR_PARTY_SECOND_OPINION=false)")
    started = time.perf_counter()
    try:
        res = await _engine_client(request, "party").recognize(
            raw, filename, ctype, model="party"
        )
    except Exception as exc:  # noqa: BLE001 - a second opinion may not fail the request
        logger.warning("party second opinion failed: {}", exc)
        return SecondOpinion(engine="party", model="party", error=str(exc),
                             timing_ms=int((time.perf_counter() - started) * 1000))
    return SecondOpinion(engine="party", model=res.model, text=res.text,
                         lines=res.lines, confidence=res.confidence,
                         timing_ms=res.timing_ms or int((time.perf_counter() - started) * 1000))


async def _second_opinion_within(task: asyncio.Future,
                                 grace_s: float) -> SecondOpinion | None:
    """The second opinion, or the reason it is missing — never a held answer.

    Called once the requested engine has its result. Party has been running
    alongside it the whole time, so a page it finishes in the primary's own time
    costs nothing; this bounds only the wait *after* that (#149). Before, the
    answer waited for party unconditionally, and in a burst the n-th request
    waited for n-1 party pages at 30-80 s each.

    On the deadline the party call is **cancelled** rather than left to finish in
    the background. Neither choice frees party: it reads the page in a worker
    thread, which a cancelled request cannot interrupt, so the page is read
    either way. Letting the gateway's task run on would only hold a connection
    open to receive a result no response can still carry.
    """
    try:
        return await asyncio.wait_for(task, timeout=grace_s)
    except asyncio.TimeoutError:
        logger.warning("party second opinion dropped: no answer within {:.0f}s "
                       "of the primary result", grace_s)
        return SecondOpinion(
            engine="party", model="party",
            error=f"timed out: no answer within {grace_s:.0f}s of the primary result")


@router.post(
    "/recognize",
    response_model=RecognitionResult,
    tags=["recognition"],
    dependencies=[Depends(require_api_key)],
)
async def recognize(
    request: Request,
    image: UploadFile = File(...),
    model: str = Form(...),
    lines: str | None = Form(None),
    second_opinion: str | None = Form(
        None, description="'party' to have party read the same image alongside; "
                          "off unless asked (#265)"),
    decoder: str | None = Form(None, description=_DECODER_FIELD),
) -> RecognitionResult:
    wanted = _wants_second_opinion(second_opinion)
    engine, spec = _resolve_spec_strict(request, model)   # 404 on an unrunnable id (#21)
    decoder_lm = _decoder_lm(decoder, model, engine, spec)
    _count(request, model)
    raw = await image.read()
    filename = image.filename or "image"
    ctype = image.content_type or "application/octet-stream"
    _require_image(raw, filename)
    # Parsed once, up front: a malformed ``lines`` is the caller's 400 whichever
    # engine would have read it. kraken, TrOCR and a line-level VLM read exactly
    # these lines; party and a page-level VLM read the page and ignore them.
    given = _parse_lines(lines)

    # Each engine wants a different model reference: kraken/party download by
    # Zenodo DOI, trocr loads by HF repo, vllm uses the registry id (= its
    # --served-model-name). If the model isn't in the registry (spec is None),
    # the caller already passed a raw ref (e.g. a DOI), so use it verbatim.
    #
    # ``local_path`` comes FIRST for the engines that resolve a reference to a
    # file: a model this box trained has no DOI and no hub repo, and the engine
    # has no registry to look one up in (#36). The response still reports the
    # registry id — the path is how the engine finds the weights, not what the
    # caller asked for.
    kraken_ref = _kraken_ref(spec, model)
    trocr_ref = (spec.local_path or spec.hf_repo or spec.id) if spec else model

    # Party reads the image alongside the requested engine when the caller asked
    # for it (#265). Started here and awaited at the end, so the two run
    # concurrently: the cost of the second opinion is the slower of the two, not
    # the sum. It is a task rather than an awaited call for exactly that reason.
    party_task = asyncio.ensure_future(
        _party_second_opinion(request, engine, raw, filename, ctype, wanted)
    )

    grace_s = _settings(request).party_second_opinion_grace_s

    async def _with_second_opinion(result: RecognitionResult) -> RecognitionResult:
        result.second_opinion = await _second_opinion_within(party_task, grace_s)
        return result

    try:
        # kraken & party segment internally → one engine call.
        if engine == "kraken":
            res = await _kraken_client(request).recognize(
                raw, filename, ctype, model=kraken_ref, lines=given,
                **({"decoder_lm": decoder_lm} if decoder_lm else {}),
            )
            res.model = model  # echo the id the caller requested
            return await _with_second_opinion(res)
        if engine == "party":
            party_task.cancel()  # party IS the engine here; no second opinion
            return await _engine_client(request, "party").recognize(
                raw, filename, ctype, model=model
            )

        # trocr is line-level (engine handles one line) → gateway segments + crops.
        if engine == "trocr":
            return await _with_second_opinion(
                await _recognize_trocr_page(request, raw, filename, ctype, model, trocr_ref,
                                            given=given)
            )

        # vLLM: page = one call; line = segment + per-line chat; block =
        # segment + one chat per lines_per_crop lines (#186), one Line each.
        if engine == "vllm":
            assert spec is not None
            port = await _ensure_vllm_port(request, model)
            vclient = _vllm_client(request, port)
            max_tokens = generation_budget(spec, _settings(request))
            if spec.level == "page":
                return await _with_second_opinion(
                    await recognize_page_vllm(
                        raw, ctype, spec, vclient, max_tokens,
                        visual_budget(spec, _settings(request)),
                    )
                )

            async def _vllm_line(line_img: bytes, line_ct: str) -> tuple[str, float | None]:
                return await vclient.transcribe_image_scored(
                    spec.id, line_img, line_ct, spec.prompt, max_tokens
                )

            return await _with_second_opinion(
                await recognize_lines(
                    raw, filename, ctype, model, "vllm", _kraken_client(request), _vllm_line,
                    concurrency=_settings(request).line_concurrency,
                    # A line-level vLLM model reads the same lines as TrOCR, so
                    # it shares the segmentation too — and carries the same id,
                    # which is what makes a per-line comparison between the two
                    # a comparison at all (#205).
                    segcache=_segcache(request),
                    lines_per_crop=spec.lines_per_crop or 1,
                    crop_scale=spec.crop_scale or 1.0,
                    max_pixels=visual_budget(spec, _settings(request)),
                    given=given,
                )
            )
    except EngineError as exc:
        raise _engine_http_error(exc) from exc
    finally:
        # A request that failed, or an engine that never reached the attach step,
        # must not leave the party call running: the task would outlive the
        # response and asyncio would report it as destroyed-while-pending.
        if not party_task.done():
            party_task.cancel()

    raise HTTPException(status_code=501, detail=f"engine '{engine}' not wired yet")


@router.post(
    "/ocr",
    response_model=OcrResponse,
    # exclude_none keeps the legacy projection byte-identical when there is no
    # second opinion: this shape is what agentic_historian's KrakenResult reads,
    # and a key that is always null would be noise in every response. It appears
    # only when it carries something — a reading, or the reason there is none.
    response_model_exclude_none=True,
    tags=["recognition"],
    dependencies=[Depends(require_api_key)],
)
async def ocr(
    request: Request,
    image: UploadFile = File(...),
    model: str = Form(...),
    seg_mode: str = Form("baseline"),
    second_opinion: str | None = Form(
        None, description="'party' to have party read the same image alongside; "
                          "off unless asked (#265)"),
    decoder: str | None = Form(None, description=_DECODER_FIELD),
) -> OcrResponse:
    """Page-level convenience for agentic_historian's ``KrakenHTTPClient``,
    projected down to the minimal ``{text, confidence, model, version}`` shape.

    Auto-segmenting page OCR:
      * ``kraken`` — the engine transcribes the page directly.
      * ``trocr`` (#25) — TrOCR is line-level, so the gateway auto-segments
        internally (kraken baseline → line crops → TrOCR per line → reassembled
        top-to-bottom), matching the kraken page-level UX.
    Other engines: use ``/recognize`` (which returns the full per-line result).

    Fails loudly (#21): an unknown model id is a 404 (never ``200 {"text": ""}``)
    and an engine failure a 502, so an empty ``text`` with ``lines == 0`` means the
    page genuinely had no detected lines.
    """
    wanted = _wants_second_opinion(second_opinion)
    engine, spec = _resolve_spec_strict(request, model)   # 404 on an unrunnable id (#21)
    decoder_lm = _decoder_lm(decoder, model, engine, spec)
    _count(request, model)
    raw = await image.read()
    filename = image.filename or "image"
    ctype = image.content_type or "application/octet-stream"
    # Before the party task, not after: a second opinion is an engine call too,
    # and "no engine sees a PDF" has to mean none of them.
    _require_image(raw, filename)
    # Concurrent with the engine below — see /recognize for why it is a task.
    party_task = asyncio.ensure_future(
        _party_second_opinion(request, engine, raw, filename, ctype, wanted)
    )
    try:
        if engine == "kraken":
            # local_path first: a trained model has no DOI (#36).
            kraken_ref = _kraken_ref(spec, model)
            result = await _kraken_client(request).recognize(
                raw, filename, ctype, model=kraken_ref, lines=None,
                **({"decoder_lm": decoder_lm} if decoder_lm else {}),
            )
        elif engine == "trocr":
            trocr_ref = (spec.local_path or spec.hf_repo or spec.id) if spec else model
            result = await _recognize_trocr_page(request, raw, filename, ctype, model, trocr_ref)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"/ocr supports kraken + trocr (auto-segment); use /recognize for '{engine}'",
            )
        second = await _second_opinion_within(
            party_task, _settings(request).party_second_opinion_grace_s)
    except EngineError as exc:
        raise _engine_http_error(exc) from exc
    finally:
        if not party_task.done():
            party_task.cancel()
    return OcrResponse(
        text=result.text, confidence=result.confidence or 0.0,
        model=model, version=result.version, lines=len(result.lines),
        decoder_lm=result.decoder_lm, second_opinion=second,
    )


@router.post("/v1/chat/completions", tags=["vllm"], dependencies=[Depends(require_api_key)])
async def chat_completions(request: Request) -> dict:
    """OpenAI-compatible passthrough. Ensures the requested vLLM model is resident,
    then forwards the body to its instance."""
    body = await request.json()
    model = body.get("model")
    if not model:
        raise HTTPException(status_code=400, detail="missing 'model'")
    engine, spec = _resolve_spec(request, model)
    if engine != "vllm" or spec is None:
        raise HTTPException(status_code=400, detail=f"'{model}' is not a vLLM model")
    _count(request, model)
    port = await _ensure_vllm_port(request, model)
    try:
        return await _vllm_client(request, port).chat(body)
    except EngineError as exc:
        raise _engine_http_error(exc) from exc
