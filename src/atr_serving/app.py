"""FastAPI application factory for the ATR gateway."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from atr_serving import __version__
from atr_serving.api.routes import router
from atr_serving.api.train_routes import router as train_router
from atr_serving.config import (
    DEFAULT_INSECURE_KEY,
    REPO_ROOT,
    Settings,
    get_settings,
    is_loopback_url,
)
from atr_serving.manager import ModelManager
from atr_serving.power import PowerMeter
from atr_serving.engine_activity import EngineActivity
from atr_serving.headroom import LeaseBook
from atr_serving.lazy_engines import LazyEngines
from atr_serving.registry import Registry, load_registry
from atr_serving.segcache import SegmentationCache
from atr_serving.shared_registry import RegistryWatch
from atr_serving.overlay import load_overlay, merge


def _check_auth_hardening(settings: Settings) -> None:
    """Loud warning if the gateway is exposed with the dev default key."""
    exposed = settings.host not in {"127.0.0.1", "localhost", "::1"}
    if settings.require_auth and settings.api_key == DEFAULT_INSECURE_KEY and exposed:
        logger.warning(
            "SECURITY: gateway bound to {} with the default API key. Set a strong "
            "ATR_API_KEY in .env (python -c 'import secrets;print(secrets.token_urlsafe(32))').",
            settings.host,
        )
    if not settings.require_auth and exposed:
        logger.warning("SECURITY: auth disabled (ATR_REQUIRE_AUTH=false) on exposed host {}.", settings.host)
    if not settings.train_api_key and not is_loopback_url(settings.train_url):
        # Said at startup because the first sign otherwise is a 502 on the next
        # /train/* call — and the trainer on asteraix refuses every keyless call.
        logger.warning(
            "ATR_TRAIN_URL={} is not on this box but ATR_TRAIN_API_KEY is empty; the "
            "trainer will refuse every /train/* call. Set it to the trainer's value.",
            settings.train_url,
        )


#: Where the retired local overlay used to live, for the one log line below.
RETIRED_OVERLAY = REPO_ROOT / "config" / "models.local.yaml"


def _warn_if_the_retired_overlay_is_still_there(settings: Settings) -> None:
    """Say once that the file on disk is no longer read (#143).

    The overlay was how the trainer on this box handed over a model until it was
    retired; its entries now live in the shared registry. The file is gitignored,
    so it is still sitting in the checkout of every box that ever trained — and a
    model that used to be served from it now simply is not, with nothing said.
    That is the kind of silence this codebase keeps finding in its own history,
    so: name the file, name what to do.
    """
    if settings.models_overlay is not None:
        return
    if not RETIRED_OVERLAY.is_file():
        return
    logger.warning(
        "{} is no longer read: the local overlay was retired with the trainer "
        "that wrote it (#143), and its registrations belong in the shared "
        "registry under {}. Nothing on this box serves from it. Delete it, or "
        "set ATR_MODELS_OVERLAY to read it again.",
        RETIRED_OVERLAY, settings.registry_root or "<registry_root, unset>")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    registry: Registry = load_registry(settings.models_config)
    logger.info("Loaded {} models from {}", len(registry), settings.models_config)

    # Locally trained models join the registry here, and only if the promotion
    # gate has proven them servable — `merge` drops anything still disabled. An
    # id that exists in both files is a hard error rather than a silent shadow:
    # when two sets of weights answer to one name you cannot tell which one
    # transcribed a page, which is #30/#31 with extra steps.
    watch: RegistryWatch | None = None
    _warn_if_the_retired_overlay_is_still_there(settings)
    if settings.registry_root is None:
        trained = load_overlay(settings.models_overlay) if settings.models_overlay else []
        if trained:
            tracked = len(registry)
            registry = merge(registry, trained)
            logger.info("Merged {} of {} trained model(s) from {} ({} still awaiting the "
                        "promotion gate)", len(registry) - tracked, len(trained),
                        settings.models_overlay,
                        len(trained) - (len(registry) - tracked))
    else:
        # The shared registry (#138): the same overlay as above, plus the trainer's
        # trained/ on the share, published and read by the watch — in a thread, so
        # a share that does not answer cannot keep the curated models from serving.
        watch = RegistryWatch(registry, root=settings.registry_root,
                              overlay=settings.models_overlay,
                              source=settings.models_config,
                              interval_s=settings.registry_reload_interval_s)
        registry = watch.initial()
    _check_auth_hardening(settings)

    manager = ModelManager(registry, settings)
    # Passive: one nvidia-smi query every two seconds, no load (#240). Started
    # with the server, not here, so building an app for a test reads no card.
    meter = PowerMeter(interval_s=settings.power_sample_s) if settings.power_sample_s > 0 else None

    # The gateway holds the headroom leases, not the client (agentic_historian#473):
    # what it unloaded it loads back itself, also after a restart of its own.
    # A lazy engine (party, #298) starts with its next call and is not restored
    # at a lease's end; the sweep stops it after engine_unload_idle_s idle.
    activity = EngineActivity()
    app_state: dict = {}
    lazy = LazyEngines(settings, lambda: app_state["app"].state.registry, manager, activity)
    leases = LeaseBook(settings.headroom_state_path, start_unit=lazy.restore_unit)
    lazy.leases = leases

    async def reaper() -> None:  # pragma: no cover - lifecycle loop
        while True:
            try:
                await asyncio.to_thread(leases.reap)
            except Exception as exc:  # noqa: BLE001 — the loop must survive one bad tick
                logger.error("headroom reaper: {}", exc)
            try:
                await asyncio.to_thread(lazy.sweep)
            except Exception as exc:  # noqa: BLE001
                logger.error("lazy engine sweep: {}", exc)
            await asyncio.sleep(settings.headroom_check_s)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # pragma: no cover - lifecycle hook
        if meter is not None:
            meter.start()
        reaping = asyncio.create_task(reaper())
        yield
        reaping.cancel()
        if meter is not None:
            meter.stop()
        manager.shutdown()

    app = FastAPI(
        title="serving-atr-inference",
        version=__version__,
        summary="Flexible ATR/OCR/HTR inference gateway",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.model_manager = manager
    app.state.power = meter
    app_state["app"] = app
    app.state.engine_activity = activity
    app.state.headroom = leases
    app.state.lazy_engines = lazy
    app.state.registry_watch = watch
    # One segmentation per page rather than one per line-level engine (#205).
    # Per process, because that is the scope in which one page's recognitions
    # run; a request-scoped cache would not help at all, since the duplicate
    # segmentations arrive as separate requests.
    app.state.segcache = SegmentationCache(
        max_entries=settings.segcache_entries, ttl_s=settings.segcache_ttl_s)
    if watch is not None:
        watch.start(app.state)
    app.include_router(router)
    app.include_router(train_router)
    return app


app = create_app()
