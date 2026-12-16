"""Kraken engine service — blla segmentation + kraken recognition models.

kraken 7.x flow (verified against the installed lib):
  - download a Zenodo model by DOI via ``htrmopo.get_model``
  - segment with ``blla.segment(im)`` (built-in default segmentation model)
  - recognise with ``rpred.rpred(net, im, segmentation)`` where the net comes
    from ``atr_serving.kraken_loader`` → ``kraken.lib.models.load_any``, which is
    what produces the ``TorchSeqRecognizer`` rpred's signature demands

Lazy-loads recognition models and keeps the most recent
KRAKEN_MODEL_CACHE_SIZE resident (default 3) — a cold load is 90-130 s
and the ensemble asks for several models per page (#81).

Thread-safety (#111): every forward pass — blla, rpred and the YOLO region
detector — runs on the threadpool via ``run_in_threadpool``, so the ASGI event
loop stays free for ``/health`` and for other requests while the GPU works.
``_model_lock`` serialises recognition together with the model cache, so a
request never runs on a model another one just swapped in; ``_regions_lock``
does the same for the lazily loaded region detector. ``/segment`` alone is not
serialised against recognition (see :func:`_run_segmentation`).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from importlib.metadata import version as _pkg_version
from io import BytesIO
from pathlib import Path

from starlette.concurrency import run_in_threadpool
import htrmopo
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from kraken import blla, rpred
from loguru import logger
from PIL import Image

from atr_serving.contracts import (
    DecoderLm, DecoderLmUsed, Line, RecognitionResult, Region, SegmentResponse,
)
from atr_serving.kraken_loader import load_recognition_model, resolve_weights

from . import regions as region_detect
from .lm.decoder import LmDecoder

KRAKEN_VERSION = _pkg_version("kraken")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
CACHE_DIR = Path(__file__).resolve().parent / "models_cache"
CACHE_DIR.mkdir(exist_ok=True)

app = FastAPI(title="ATR Kraken Engine", version="0.1.0")

_model_files: dict[str, Path] = {}     # model_id -> resolved .mlmodel path

# How many recognition models stay resident. One meant every switch paid a full
# load — measured at 91-130 s — and the ensemble asks for several models per page,
# so a single page loaded, evicted and reloaded the same model minutes apart (#81).
# The ensemble plans up to ENSEMBLE_PER_ENGINE (3) kraken models per page, so 3
# holds a whole page's set. Lower it if VRAM is tight; 1 restores the old behaviour.
MODEL_CACHE_SIZE = max(1, int(os.getenv("KRAKEN_MODEL_CACHE_SIZE", "3")))

#: model_id -> loaded net, most-recently-used last.
_resident: "OrderedDict[str, object]" = OrderedDict()

# One inference at a time, model swap included. The handler hands the work to
# the threadpool (#111), so two requests can now reach _recognize_one together;
# without the lock one could swap the resident model out from under the other,
# or two models could sit on the card at once. The one GPU serialises inference
# anyway — the lock only makes that explicit and safe.
_model_lock = threading.Lock()
#: The region detector loads lazily into a module global (regions._load_detector),
#: and whether ultralytics' predict is re-entrant is not something to learn in
#: production. Its own lock, so a /segment never waits for a recognition.
_regions_lock = threading.Lock()

# Give the CUDA caching allocator's idle blocks back after every request (#158).
# Measured on idhefix on 05.11.2026 after ten days of one process: 712 MiB
# allocated, 7,396 MiB reserved. The rest was activation peaks of blla on large
# pages that the allocator kept for reuse and never returned, and every MiB of it
# is a MiB the gateway's vLLM budget does not have. The price is a fresh
# cudaMalloc for the next request's peak, milliseconds against the seconds a
# page takes. "0" turns it off, to measure the other side of that trade.
RELEASE_CUDA_CACHE = os.getenv("KRAKEN_RELEASE_CUDA_CACHE", "1") != "0"
#: One warning per distinct failure, not one per request.
_cache_release_failure: str | None = None


#: ``owner/name`` — a Hugging Face model repo. A DOI has the same shape
#: (``10.5281/zenodo.123``), so a reference starting with ``10.`` is never one.
_HF_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def is_hf_repo(ref: str) -> bool:
    return bool(_HF_REPO.match(ref or "")) and not ref.startswith("10.")


def _fetch_hf(repo_id: str, dest: Path) -> Path:
    """The weights of a kraken model published on the Hugging Face hub.

    dh-unibe publishes its kraken models there (``kraken-medieval-german-v2``,
    with an HF DOI, not a Zenodo one), and htrmopo resolves Zenodo only, so a
    model the training service had already published could not be registered
    by its repo (#903). Only the weights and ``metadata.json`` are fetched; the
    hub token, when the repo is private, comes from the environment as for every
    other engine.
    """
    from huggingface_hub import snapshot_download
    logger.info("Fetching kraken model {} from the Hugging Face hub -> {}", repo_id, dest)
    got = Path(snapshot_download(repo_id=repo_id, local_dir=str(dest),
                                 allow_patterns=["*.mlmodel", "*.safetensors", "metadata.json"]))
    cands = sorted(got.rglob("*.mlmodel")) + sorted(got.rglob("*.safetensors"))
    if not cands:
        raise RuntimeError(f"no kraken weights (*.mlmodel, *.safetensors) in hub repo {repo_id}")
    return cands[0]


def _model_file(model_id: str) -> Path:
    """A kraken model reference → a weights file on this box.

    A **local path** (file or registered model directory) is used as-is: models
    this box trained have no DOI, and the gateway sends their ``local_path`` as
    the reference precisely because the engine has no registry to look one up in
    (#36). An ``owner/name`` reference is a Hugging Face repo, fetched once.
    Anything else is a Zenodo DOI, downloaded once.

    Each downloaded model gets its own cache subdir (htrmopo.get_model drops the
    weights + metadata.json directly into ``path``, so a shared dir would mix
    models).
    """
    if model_id in _model_files:
        return _model_files[model_id]
    local = resolve_weights(model_id)
    if local is not None:
        logger.info("Using local kraken weights for {}: {}", model_id, local)
        _model_files[model_id] = local
        return local
    dest = CACHE_DIR / model_id.replace("/", "_")
    # CoreML first: it is the only format load_any can serve (see kraken_loader).
    existing = (sorted(dest.glob("*.mlmodel")) + sorted(dest.glob("*.safetensors"))
                if dest.is_dir() else [])
    if existing:
        p = existing[0]
    elif is_hf_repo(model_id):
        dest.mkdir(parents=True, exist_ok=True)
        p = _fetch_hf(model_id, dest)
    else:
        dest.mkdir(parents=True, exist_ok=True)
        logger.info("Fetching kraken model {} via htrmopo -> {}", model_id, dest)
        got = Path(htrmopo.get_model(model_id, path=str(dest)))
        cands = (
            sorted(got.rglob("*.mlmodel")) or [f for f in got.rglob("*") if f.is_file()]
            if got.is_dir() else [got]
        )
        if not cands:
            raise RuntimeError(f"no model file found under {got}")
        p = cands[0]
    _model_files[model_id] = p
    return p


def _load(model_id: str):
    """The loaded net for *model_id*, from the LRU when possible.

    A hit is what makes a multi-model page viable: the load itself is 90-130 s and
    the ensemble asks for several models per page, so with one slot the same model
    was loaded, evicted and loaded again within minutes.
    """
    net = _resident.get(model_id)
    if net is not None:
        _resident.move_to_end(model_id)                    # mark most-recently used
        return net
    path = _model_file(model_id)
    logger.info("Loading recognition model {} from {} on {} (cache {}/{})",
                model_id, path, DEVICE, len(_resident), MODEL_CACHE_SIZE)
    net = load_recognition_model(path, device=DEVICE)
    _resident[model_id] = net
    while len(_resident) > MODEL_CACHE_SIZE:
        evicted_id, evicted = _resident.popitem(last=False)   # least-recently used
        # popitem already removed it, so len(_resident) IS the new occupancy.
        logger.info("Evicting recognition model {}, cache now {}/{}",
                    evicted_id, len(_resident), MODEL_CACHE_SIZE)
        del evicted
        # The eviction is pointless if the VRAM is not actually returned, and a
        # slow OOM is worse than the reload this cache exists to avoid.
        _release_cuda_cache(always=True)
    return net


def _release_cuda_cache(always: bool = False) -> None:
    """Return the allocator's unused cached blocks to the driver (#158).

    Only blocks no live tensor holds: ``empty_cache`` takes the allocator's own
    lock, so a forward pass running on another thread keeps its memory. The
    resident recognition models are live tensors and stay. ``always`` is the
    eviction, which needs it whatever ``KRAKEN_RELEASE_CUDA_CACHE`` says. Never
    raises: a request that worked must not fail on housekeeping.
    """
    global _cache_release_failure
    if not (always or RELEASE_CUDA_CACHE):
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        message = f"{type(exc).__name__}: {exc}"
        if message != _cache_release_failure:
            logger.warning("could not release the CUDA cache: {}", message)
            _cache_release_failure = message


def _read_image(data: bytes) -> Image.Image:
    try:
        return Image.open(BytesIO(data)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"unsupported image: {exc}") from exc


def _run_segmentation(img: "Image.Image"):
    """Synchronous blla segmentation. Runs on the threadpool so it never blocks
    the ASGI event loop — a blocking call in an ``async def`` handler serialises
    every request on that loop, which is the whole bug in #111.

    Not under :data:`_model_lock` when ``/segment`` calls it: blla uses its own
    segmentation model, not the resident recognition model, so a TrOCR page's
    segmentation may overlap a kraken recognition — which is what #111 is for.
    The price is two blla passes on the card at once; see #158 for kraken's
    memory on GPU 1."""
    return blla.segment(img, device=DEVICE)


def _run_recognition(net, img, seg):
    """Synchronous kraken recognition. Runs on the threadpool so it never blocks
    the ASGI event loop (#111)."""
    return list(rpred.rpred(net, img, seg))


def _recognize_one(model_id: str, img: "Image.Image", given=None,
                   decoder_lm: DecoderLm | None = None):
    """Thread-safe single-page recognition: model load + segmentation + recognition,
    all under one lock. Holds :data:`_model_lock` from the model check to the end
    of inference, so a request never runs on a model another request just loaded.

    ``given`` is a segmentation the caller brought (see :func:`_given_segmentation`);
    then blla does not run and the lines are read as drawn.

    ``decoder_lm`` puts a character language model into the decoder for this page
    (#309). The net is shared between requests, so kraken's own decoder goes back
    in before the lock is released, whatever happens. The search runs on the CPU
    inside the lock."""
    with _model_lock:
        net = _load(model_id)
        if decoder_lm is None:
            seg = given if given is not None else _run_segmentation(img)
            return seg, _run_recognition(net, img, seg)
        decoder = LmDecoder(decoder_lm, net.codec)   # refuses before any GPU work
        seg = given if given is not None else _run_segmentation(img)
        own, net.decoder = net.decoder, decoder
        try:
            return seg, _run_recognition(net, img, seg)
        finally:
            net.decoder = own


def _given_segmentation(lines: list[Line], img: "Image.Image"):
    """A kraken ``Segmentation`` from lines the caller drew, in the caller's order.

    Why at all: a page whose lines a human or Transkribus already drew should be
    read on *those* lines. blla re-segmenting it loses some and invents others —
    on A V 1447 it left 23 of 258 transcribed lines without text where
    Transkribus' own lines left 9 — and the reading then cannot be put back onto
    the page it came from line for line.

    Each line needs a baseline; one without gets a straight one a quarter of the
    box height above the bottom of its bbox. The polygon is ``boundary`` when
    given, else the bbox as a rectangle. A line with neither is refused (400),
    because skipping it would shift every later reading onto the wrong line.
    """
    from kraken.containers import BaselineLine, Segmentation  # engine venv only

    out = []
    for i, ln in enumerate(lines):
        bl = [(int(x), int(y)) for x, y in (ln.baseline or [])]
        box = ln.bbox
        if len(bl) < 2 and box:
            x0, y0, x1, y1 = box
            y = int(y1 - (y1 - y0) / 4)
            bl = [(int(x0), y), (int(x1), y)]
        if len(bl) < 2:
            raise HTTPException(status_code=400,
                                detail=f"line {i}: no baseline and no bbox to derive one from")
        if ln.boundary and len(ln.boundary) >= 3:
            poly = [(int(x), int(y)) for x, y in ln.boundary]
        elif box:
            x0, y0, x1, y1 = (int(v) for v in box)
            poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        else:
            xs, ys = [x for x, _ in bl], [y for _, y in bl]
            h = 40
            poly = [(min(xs), min(ys) - h), (max(xs), min(ys) - h),
                    (max(xs), max(ys) + h // 4), (min(xs), max(ys) + h // 4)]
        out.append(BaselineLine(id=f"line_{i}", baseline=bl, boundary=poly,
                                regions=list(ln.regions) or None))
    return Segmentation(type="baselines", imagename="page", text_direction="horizontal-lr",
                        script_detection=False, lines=out, regions={}, line_orders=[])


def _regions_for(img, seg, line_boxes) -> tuple[list[Region], list[list[str]]]:
    """:func:`_detected_regions` for the threadpool: YOLO is a forward pass too,
    and on the event loop it held every other request as blla did (#111)."""
    with _regions_lock:
        return _detected_regions(img, seg, line_boxes)


def _geom(line) -> tuple[list[list[float]] | None, list[float] | None]:
    baseline = getattr(line, "baseline", None)
    pts = getattr(line, "boundary", None) or baseline or []
    bbox = None
    if pts:
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        bbox = [min(xs), min(ys), max(xs), max(ys)]
    bl = [[float(p[0]), float(p[1])] for p in baseline] if baseline else None
    return bl, bbox


def _line_regions(line) -> list[str]:
    """Region ids this line belongs to, as strings.

    ``BaselineLine.regions`` is a list of ids in kraken 7. Read through
    ``getattr`` because a segmenter that does not do regions is a supported
    answer, not a crash.
    """
    return [str(r) for r in (getattr(line, "regions", None) or [])]


def _segmented_by(found: list[Region]) -> str:
    """Name what actually did the work, so a reading can be traced to it."""
    if not found or not region_detect.regions_enabled():
        return "kraken-blla"
    return f"kraken-blla+{region_detect.region_model_id()}"


def _detected_regions(img, seg, line_boxes) -> tuple[list[Region], list[list[str]]]:
    """``(regions, per-line region ids)`` — YOLO's blocks when it has any.

    kraken puts every line of these pages in one implicit region, so its own
    grouping carries no information (measured 2026-09-16: 65 of 65 lines of
    ``lassberg-letter-1345`` in a single ``_``-prefixed block). When the detector
    finds real blocks they replace that; when it finds none, kraken's answer
    stands and the page behaves exactly as it did before this existed.
    """
    if not region_detect.regions_enabled():
        return _regions(seg), [_line_regions(ln) for ln in seg.lines]

    found = region_detect.detect_regions(img)
    if not found:
        return _regions(seg), [_line_regions(ln) for ln in seg.lines]

    assigned = region_detect.assign_regions(line_boxes, found)
    return ([Region(id=r.id, type=r.type, bbox=list(r.bbox)) for r in found], assigned)


def _regions(seg) -> list[Region]:
    """The blocks kraken found, flattened out of its ``{type: [region]}`` map.

    kraken has computed these on every page this service has ever segmented and
    the response never carried them, so every caller saw one flat list of lines
    and had to guess at the order. The type is kept — a margin and a body are
    both regions and only one of them belongs in the running text.
    """
    found = getattr(seg, "regions", None) or {}
    groups = found.items() if hasattr(found, "items") else [("text", found)]
    out: list[Region] = []
    for kind, items in groups:
        for region in items or []:
            _, bbox = _geom(region)
            out.append(Region(
                id=str(getattr(region, "id", f"{kind}-{len(out)}")),
                type=str(kind), bbox=bbox))
    return out


def _reading_order(seg, line_count: int) -> list[int]:
    """kraken's own reading order, if it produced a usable one.

    ``line_orders`` is a list of orders; the first is kraken's preferred. It is
    validated as a **permutation** of the line indices before being handed on,
    because an order that drops or repeats an index would silently lose or
    duplicate text — a corpus wrong in a way that reads as fluent.
    """
    orders = getattr(seg, "line_orders", None) or []
    for order in orders:
        try:
            candidate = [int(i) for i in order]
        except (TypeError, ValueError):
            continue
        if sorted(candidate) == list(range(line_count)):
            return candidate
        logger.warning(
            "kraken reading order covers {} of {} line(s) — ignoring it",
            len(set(candidate)), line_count)
    return []


def _record_text(rec) -> str:
    return getattr(rec, "prediction", None) or str(rec)


def _record_conf(rec) -> float | None:
    c = getattr(rec, "confidences", None)
    return (sum(c) / len(c)) if c else None


#: One warning per distinct failure, not one per /health poll.
_cuda_stats_failure: str | None = None


def _cuda_memory() -> dict | None:
    """The CUDA caching allocator's view of this process, in MiB (#158).

    ``allocated_mib`` is what live tensors hold, ``reserved_mib`` what the
    allocator keeps cached for reuse, ``max_reserved_mib`` the peak since start.
    Allocated growing means a leak; reserved growing while allocated stays flat
    means the cache — the question #158 has to answer before anything is done
    about it. Read-only; the release is :func:`_release_cuda_cache`.

    ``None`` on CPU, and ``None`` rather than an exception when torch cannot
    answer: /health must always answer, or the gateway reports a working kraken
    as down (#149 is that bug for party).
    """
    global _cuda_stats_failure
    try:
        if not torch.cuda.is_available():
            return None
        mib = 1024 * 1024
        return {
            "allocated_mib": torch.cuda.memory_allocated(DEVICE) // mib,
            "reserved_mib": torch.cuda.memory_reserved(DEVICE) // mib,
            "max_reserved_mib": torch.cuda.max_memory_reserved(DEVICE) // mib,
        }
    except Exception as exc:  # noqa: BLE001 — a statistic never costs the health check
        message = f"{type(exc).__name__}: {exc}"
        if message != _cuda_stats_failure:
            logger.warning("CUDA memory statistics unavailable: {}", message)
            _cuda_stats_failure = message
        return None


@app.get("/health")
async def health():
    return JSONResponse({
        "status": "ok", "device": DEVICE, "kraken": KRAKEN_VERSION,
        "resident_models": list(_resident),
        "model_cache_size": MODEL_CACHE_SIZE,
        "cuda": _cuda_memory(),
    })


@app.get("/models")
async def list_models():
    return {"models": list(_model_files)}


@app.post("/segment", response_model=SegmentResponse)
async def segment(image: UploadFile = File(...), mode: str = Form(default="baseline")):
    try:
        return await _segment(image)
    finally:
        # After the regions too (YOLO is a forward pass), and after a failure:
        # the 23 GB of 21.09. came from one oversized input (#158).
        await run_in_threadpool(_release_cuda_cache)


async def _segment(image: UploadFile) -> SegmentResponse:
    img = _read_image(await image.read())
    # Off the event loop (#111): the loop stays free for other requests and
    # /health while blla and the region detector work.
    try:
        seg = await run_in_threadpool(_run_segmentation, img)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"segmentation failed: {exc}") from exc
    geoms = [_geom(ln) for ln in seg.lines]
    found, assigned = await run_in_threadpool(_regions_for, img, seg,
                                              [bbox for _, bbox in geoms])
    lines = [Line(order=idx, baseline=bl, bbox=bbox, regions=assigned[idx])
             for idx, (bl, bbox) in enumerate(geoms)]
    return SegmentResponse(
        lines=lines, segmented_by=_segmented_by(found),
        regions=found, reading_order=_reading_order(seg, len(lines)))


@app.post("/recognize", response_model=RecognitionResult)
async def recognize(
    image: UploadFile = File(...),
    model: str = Form(...),
    lines: str | None = Form(default=None),  # the caller's lines: read on them, no blla
    decoder_lm: str | None = Form(default=None),  # contracts.DecoderLm as JSON (#309)
):
    try:
        return await _recognize(image, model, lines, decoder_lm)
    finally:
        await run_in_threadpool(_release_cuda_cache)  # #158, as in /segment


async def _recognize(image: UploadFile, model: str, lines: str | None,
                     decoder_lm: str | None = None) -> RecognitionResult:
    t0 = time.perf_counter()
    img = _read_image(await image.read())
    given_lines: list[Line] = []
    if lines:
        try:
            given_lines = [Line(**ln) for ln in json.loads(lines)]
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"invalid lines JSON: {exc}") from exc
    given = _given_segmentation(given_lines, img) if given_lines else None
    lm: DecoderLm | None = None
    if decoder_lm:
        try:
            lm = DecoderLm.model_validate_json(decoder_lm)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"invalid decoder_lm: {exc}") from exc
    # Off the event loop (#111): the loop stays free for other requests and
    # /health while the model loads and the GPU works.
    try:
        args = (model, img) if given is None else (model, img, given)
        seg, records = await run_in_threadpool(_recognize_one, *args,
                                               **({"decoder_lm": lm} if lm else {}))
    except HTTPException:
        raise  # _load's own answers (unknown model, ...) keep their status
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"recognition failed: {exc}") from exc

    out: list[Line] = []
    texts: list[str] = []
    confs: list[float] = []
    if given_lines:
        # The caller's lines are the page's; YOLO would regroup what it drew.
        assigned = [list(ln.regions) for ln in given_lines]
    else:
        _, assigned = await run_in_threadpool(_regions_for, img, seg,
                                              [_geom(ln)[1] for ln in seg.lines])
    for idx, (ln, rec) in enumerate(zip(seg.lines, records)):
        text = _record_text(rec)
        conf = _record_conf(rec)
        if conf is not None:
            confs.append(conf)
        if given_lines:
            src = given_lines[idx]
            bl, bbox = src.baseline, src.bbox or _geom(ln)[1]
        else:
            bl, bbox = _geom(ln)
        out.append(Line(order=idx, baseline=bl, bbox=bbox, text=text, confidence=conf,
                        regions=assigned[idx]))
        texts.append(text)

    return RecognitionResult(
        model=model, engine="kraken", text="\n".join(texts), lines=out,
        confidence=(sum(confs) / len(confs)) if confs else None,
        timing_ms=int((time.perf_counter() - t0) * 1000),
        segmented_by="given" if given_lines else "kraken-blla", version=KRAKEN_VERSION,
        decoder_lm=DecoderLmUsed.of(lm) if lm else None,
    )


@app.post("/ocr", response_model=RecognitionResult)
async def ocr(
    image: UploadFile = File(...),
    model: str = Form(...),
    seg_mode: str = Form(default="baseline"),
    lines: str | None = Form(default=None),
    decoder_lm: str | None = Form(default=None),
):
    return await recognize(image=image, model=model, lines=lines, decoder_lm=decoder_lm)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8201)
