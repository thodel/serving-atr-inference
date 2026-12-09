"""Recognition orchestration shared across engines.

Currently: vLLM page-level (one call) and line-level (segment -> crop -> per-line
call -> assemble). The line path reuses the kraken baseline segmenter, so a
line-level VLM (LightOnOCR, the OCS Qwen fine-tune) and TrOCR share the same
segmentation step.
"""

from __future__ import annotations

import io
import asyncio
import math
import time
from typing import Awaitable, Callable

from loguru import logger
from PIL import Image

from atr_serving import __version__
from atr_serving.api.schemas import Line, RecognitionResult, SegmentResponse
from atr_serving.image_io import decode_image, encode_png, fit_pixel_budget
from atr_serving.seam import VLM_PIXEL_BUDGET
from atr_serving.segcache import segmentation_id

#: What reading one line gives: its text, or its text and a confidence.
#:
#: The confidence is the **mean probability of the tokens the model generated**
#: for the line (escriptorium#32): TrOCR's from its beam scores, a line VLM's
#: from vLLM's logprobs. ``None`` where the backend gives none. It is the
#: model's own number and says nothing about another model's: two readings of a
#: line are comparable by it only when the same model made both, which is the
#: rule eScriptorium's combination applies (by ``model``).
LineReading = str | tuple[str, float | None]

# async (line_image_bytes, content_type) -> LineReading
RecognizeLine = Callable[[bytes, str], Awaitable[LineReading]]


def mean_token_probability(logprobs) -> float | None:
    """The arithmetic mean of ``exp(logprob)`` over generated tokens.

    Arithmetic, like kraken's mean character confidence, so the scale is the
    familiar one (0..1, a sure line near 1). Tokens without a finite logprob are
    left out; no tokens at all is ``None``, not 0 — an empty reading is not a
    reading the model was sure was wrong.
    """
    probs = [math.exp(lp) for lp in logprobs
             if lp is not None and math.isfinite(lp)]
    return sum(probs) / len(probs) if probs else None


def _split_reading(reading: LineReading) -> tuple[str, float | None]:
    if isinstance(reading, tuple):
        text, confidence = reading
        return text, confidence
    return reading, None


def _bbox_from_line(ln: Line, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Pixel bbox for a segmented line: prefer an explicit bbox, else derive one
    from the baseline polygon (with vertical padding, since baselines are flat)."""
    if ln.bbox and len(ln.bbox) == 4:
        x0, y0, x1, y1 = ln.bbox
    elif ln.baseline:
        xs = [p[0] for p in ln.baseline]
        ys = [p[1] for p in ln.baseline]
        x0, x1 = min(xs), max(xs)
        y_base = max(ys)
        height = max(16.0, (x1 - x0) * 0.04)
        y0, y1 = min(ys) - height, y_base + height * 0.4
    else:
        return None
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def crop_line(img: Image.Image, ln: Line) -> Image.Image | None:
    box = _bbox_from_line(ln, *img.size)
    return img.crop(box) if box else None


def strips(order: list[int], lines, size: int) -> list[list[int]]:
    """Consecutive lines in reading order, ``size`` at a time, never across a
    region: a strip that ran from the end of a margin note into the body text
    would hand the model two texts glued together and ask for one."""
    groups: list[list[int]] = []
    for position in order:
        regions = tuple(getattr(lines[position], "regions", None) or ())
        last = groups[-1] if groups else None
        if (last and len(last) < size
                and tuple(getattr(lines[last[-1]], "regions", None) or ()) == regions):
            last.append(position)
        else:
            groups.append([position])
    return groups


def crop_box(img: Image.Image, lines: list[Line]) -> tuple[int, int, int, int] | None:
    """The pixel box around all of ``lines``, or None when none has geometry."""
    boxes = [b for b in (_bbox_from_line(ln, *img.size) for ln in lines) if b]
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def crop_strip(img: Image.Image, lines: list[Line], scale: float = 1.0,
               max_pixels: int | None = None) -> Image.Image | None:
    """The box around several lines, enlarged ``scale`` times, within ``max_pixels``.

    Enlarging adds no information, and that is not what it is for. A model that
    sees an image as one discrete code per 16 x 16 pixels (Apertus 1.5) cannot
    represent a letter smaller than a cell, whatever the language model behind
    it knows; at 2x a letter of 8-12 px spans one to two cells instead of less
    than one (training-atr-models#314, #317).

    ``max_pixels`` caps the result, enlargement included. Four lines of a large
    scan are already most of a model's budget: on 2026-10-30 a 2x strip of an
    Aarau page (scans ~5000 px wide) took Apertus' EngineCore down, page after
    page, while Basel's small scans read fine.
    """
    box = crop_box(img, lines)
    if box is None:
        return None
    crop = img.crop(box)
    if max_pixels:
        scale = min(scale, (max_pixels / (crop.width * crop.height)) ** 0.5)
    if scale != 1.0:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                           Image.Resampling.BICUBIC)
    return crop


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generation_budget(spec, settings) -> int:
    """How many tokens this model may generate for one call (#131).

    Three sources, most specific first: the model's own ``max_new_tokens``, the
    default for its level, and — always — the ceiling of what the served context
    can hold. The global setting was the only one of the three for a long time,
    at 512: ample for a line crop, and short enough for a page that
    ``qwen3vl-german-xix-v1`` and ``qwen3vl-8b-hebrew`` both produced readings
    that stopped mid-sentence and returned ``200``.

    The clamp is not decoration. ``vllm_max_model_len`` is 16384 and has to hold
    the prompt and, at page level, the image — which is most of it. A request for
    more output than the context has room for does not produce a long
    transcription, it produces an error at generation time, which is a worse
    failure than the truncation this is fixing.
    """
    # A strip is k lines in one call (#186, training-atr-models#317): the line
    # default is per line, so a strip without its own figure gets k of them, or
    # its readings stop after the first lines and still return 200.
    wanted = spec.max_new_tokens or (
        settings.vllm_max_new_tokens_page if spec.level == "page"
        else settings.vllm_max_new_tokens * max(1, getattr(spec, "lines_per_crop", None) or 1)
    )
    limit = settings.vllm_max_model_len
    if not limit:
        return wanted
    room = max(1, limit - settings.vllm_prompt_reserve_tokens)
    if wanted > room:
        logger.warning(
            "{}: {} generation tokens do not fit a {}-token context with {} "
            "reserved for the prompt and image — capped at {}",
            spec.id, wanted, limit, settings.vllm_prompt_reserve_tokens, room,
        )
        return room
    return wanted


def visual_budget(spec, settings) -> int | None:
    """Pixels one image may carry into this model, or None to send it untouched.

    **Serving has to replay the scale training used.** The fine-tune pinned every
    page to ``VLM_PIXEL_BUDGET["page"]`` — 2048 visual tokens against Qwen3-VL's
    32x32 grid — and passed it on the command line
    (``training/vlm_cmd.py``). Nothing applied it on the way out: ``vllm serve``
    is launched with no processor kwargs and the request path never resized, so a
    full archival scan arrived at the model's own default, which for Qwen3-VL is
    **16384 tokens an image**. Eight times the training scale, and more than the
    whole 16384-token context this gateway serves with.

    The symptom is not an error. A model given an image at a scale it never
    trained on does not fail, it answers briefly.

    **That is a real asymmetry and it was not the cause of the case that found
    it.** ``qwen3vl-german-xix-v1`` read ten pages of Lassberg correspondence and
    returned 3 to 36 characters each — correct German every time, always the
    largest writing on the page, ``finish_reason`` ``stop`` rather than ``length``
    (agentic_historian#435). Applying the budget did not change those readings,
    and the reason came out later, from ``qwen3vl-german-xix-v2``'s model card:
    v1 was trained on a corpus whose PageXML converter had truncated lines to
    their first word, so it had learned to write the first word and stop. On the
    published federal-minutes benchmark it did exactly that on 507 of 2751 lines;
    v2, the same data after the fix, on none.

    Two lessons, and the second is the one that keeps this docstring honest. A
    scale mismatch is worth fixing on its own terms. And a plausible mechanism
    that explains a symptom is not the same as the mechanism that caused it —
    what separated them here was a benchmark, not an argument.

    The same three-source shape as ``generation_budget``: the model's own
    ``max_pixels``, then its level's training budget, and a setting that turns the
    whole thing off for anyone who needs the old behaviour back.
    """
    if not settings.vllm_visual_budget:
        return None
    return spec.max_pixels or VLM_PIXEL_BUDGET.get(spec.level)


def fit_to_budget(image: bytes, content_type: str, max_pixels: int | None,
                  model_id: str = "?") -> tuple[bytes, str]:
    """``(bytes, content_type)`` for this image within ``max_pixels``.

    Returns the original bytes untouched when there is no budget, when the image
    already fits, or when it cannot be decoded — a page that PIL cannot open is
    the engine's problem to report, not this function's to hide behind a 500.
    """
    if not max_pixels:
        return image, content_type
    try:
        img = decode_image(image)
    except Exception as exc:  # noqa: BLE001 — the engine reports a bad image, not us
        logger.warning("{}: cannot decode image to apply the visual budget: {}",
                       model_id, exc)
        return image, content_type

    fitted = fit_pixel_budget(img, max_pixels)
    if fitted is img:
        return image, content_type

    # 32 px is Qwen3-VL's cell (patch 16 x merge 2) and Qwen3.5's, not a property of
    # the format. olmOCR-2's is 28 px, so a 262,144-pixel budget is 334 tokens there;
    # Gemma 4's is 48 px and it does not divide an area at all — it rounds the request
    # up to the cheapest of five legal soft-token steps, which for that budget is 140
    # (measured on transformers 5.17.0; training-atr-models docs/BASE_MODEL_LADDER.md).
    # This gateway holds no processor on this path, so the figure names its assumption
    # instead of presenting it as a measurement (training-atr-models#135, F2).
    logger.info("{}: image {}x{} -> {}x{} for a {}-pixel budget "
                "(~{} visual tokens, assuming a 32 px cell)",
                model_id, img.width, img.height, fitted.width, fitted.height,
                max_pixels, max_pixels // (32 * 32))
    return encode_png(fitted), "image/png"


async def recognize_page_vllm(image, content_type, spec, vllm_client, max_tokens,
                              max_pixels: int | None = None) -> RecognitionResult:
    """Page-level VLM: send the whole image in one chat call.

    Reports truncation. A page is many times more output than a line, and
    ``vllm_max_new_tokens`` is sized for a line by default — so this is the path
    where the ceiling is actually reachable, and where hitting it silently costs
    the most: a whole corpus of readings that stop partway and look like the model
    simply gave up.
    """
    t0 = time.perf_counter()
    image, content_type = fit_to_budget(image, content_type, max_pixels, spec.id)
    text, finish_reason = await vllm_client.transcribe_image_detail(
        spec.id, image, content_type, spec.prompt, max_tokens
    )
    truncated = finish_reason == "length"
    if truncated:
        logger.warning(
            "{}: reading hit the {}-token ceiling and was cut off — raise this "
            "model's max_new_tokens in the registry, or "
            "ATR_VLLM_MAX_NEW_TOKENS_PAGE for every page model (#131)",
            spec.id, max_tokens,
        )
    return RecognitionResult(
        model=spec.id, engine="vllm", text=text, lines=[], truncated=truncated,
        timing_ms=int((time.perf_counter() - t0) * 1000), version=__version__,
    )


def order_lines(seg) -> list[int]:
    """Indices into ``seg.lines``, in reading order.

    Three sources, most trustworthy first.

    1. **The segmenter's own order.** kraken computes one per page and this
       pipeline discarded it along with the regions.
    2. **Region order.** Lines grouped by the region they sit in, regions taken
       top to bottom then left to right, lines inside a region in the order the
       segmenter emitted them. This is what makes a marginal note read as a
       marginal note instead of interrupting a sentence in the body.
    3. **As segmented.** No regions, no order: the old behaviour, which is
       correct for a plain single-column page and was being applied to every
       page regardless.

    Measured on the Lassberg letters (2026-09-16): dense pages with marginalia
    came back with plenty of characters in an order that was not the text —
    ``lassberg-letter-1345`` returned 2257 of them, unreadable, while a clean
    single-column page of the same run read fine. That difference is this
    function.
    """
    lines = list(getattr(seg, "lines", []) or [])
    count = len(lines)
    if count < 2:
        return list(range(count))

    try:
        given = [int(i) for i in (getattr(seg, "reading_order", None) or [])]
    except (TypeError, ValueError):
        # The contract says list[int] and pydantic enforces it on the wire, but
        # this also runs against whatever a future segmenter hands over in
        # process. An unusable order is a fallback, never an exception that
        # costs the page.
        logger.warning("unusable reading order from {} — falling back",
                       getattr(seg, "segmented_by", "?"))
        given = []
    if sorted(given) == list(range(count)):
        return given
    if given:
        logger.warning("reading order from {} is not a permutation of {} line(s) — "
                       "falling back to region order",
                       getattr(seg, "segmented_by", "?"), count)

    regions = {r.id: r for r in (getattr(seg, "regions", None) or [])}
    if not regions or not any(getattr(ln, "regions", None) for ln in lines):
        return list(range(count))

    def region_key(region_id: str) -> tuple[float, float]:
        bbox = getattr(regions.get(region_id), "bbox", None)
        # Top to bottom, then left to right. A region the segmenter gave no
        # geometry sorts last rather than first: better to append a block of
        # unknown placement than to open the page with it.
        return (bbox[1], bbox[0]) if bbox else (float("inf"), float("inf"))

    def line_key(index: int) -> tuple[float, float, int]:
        ids = [str(r) for r in (getattr(lines[index], "regions", None) or [])]
        # A line in no region keeps its place relative to the page rather than
        # being swept to the end: its own y, against the regions' y.
        if not ids:
            bbox = getattr(lines[index], "bbox", None)
            return (bbox[1] if bbox else float("inf"), bbox[0] if bbox else 0.0, index)
        top, left = min(region_key(i) for i in ids)
        return (top, left, index)

    return sorted(range(count), key=line_key)


async def recognize_lines(
    image, filename, content_type, model_id, engine, segmenter, recognize_line: RecognizeLine,
    concurrency: int = 1,
    segcache=None,
    lines_per_crop: int = 1,
    crop_scale: float = 1.0,
    max_pixels: int | None = None,
    given: list[Line] | None = None,
) -> RecognitionResult:
    """Engine-agnostic line pipeline: segment -> crop each line -> recognize ->
    assemble. ``recognize_line`` runs one line image through whichever backend
    (a line-level vLLM model, or the TrOCR engine).

    Lines are recognised up to ``concurrency`` at a time. The loop used to await one
    line before starting the next: a 79-line page cost 79 round trips at ~0.58s each,
    about 46s, which measurement made the largest single item in an ensemble page
    (agentic_historian#404).

    **Order is reconstructed from the index, never from completion.** Concurrent
    results arrive out of order, and a transcription whose lines are shuffled is
    worse than a slow one — it would be wrong in a way that reads as plausible.

    Which index, though, is `order_lines`: the segmenter's own reading order when
    it offers one, else region by region. Cropping follows that sequence, so the
    assembled page reads in it.

    ``segcache`` segments one page once rather than once per line-level engine
    (#205): ``/segment`` is 9.0s for a 79-line page, and an ensemble page asks
    for several readings of it. Nothing about a segmentation depends on which
    model will read the lines. Passing ``None`` segments every time, which is
    what the tests of this function's own behaviour do.

    ``lines_per_crop`` above 1 reads **strips** instead of lines: that many
    consecutive lines of one region in one crop, enlarged ``crop_scale`` times
    (see :func:`crop_strip`) and kept within ``max_pixels``. Each strip comes back as one ``Line`` with the box
    around its lines and the model's text for all of them.

    ``given`` are lines the caller already has — a ground-truth PAGE file's,
    say — and the page is then **not segmented**: those lines are read, in the
    order given, and the result says ``segmented_by: "given"``, as kraken's
    does for the same request. Without this only kraken honoured ``lines`` on
    ``/recognize``; TrOCR and a line-level VLM segmented anew, so a per-line
    comparison against ground truth compared different lines
    (agentic_historian#903). A given line without usable geometry is kept, with
    empty text, so the answer has one line per line asked for and the caller
    can align by ``order``.
    """
    t0 = time.perf_counter()
    if given:
        seg = SegmentResponse(lines=list(given), segmented_by="given",
                              reading_order=list(range(len(given))))
    elif segcache is None:
        seg = await segmenter.segment(image, filename, content_type, mode="baseline")
    else:
        seg = await segcache.get(
            image, "baseline",
            lambda: segmenter.segment(image, filename, content_type, mode="baseline"))
    # From the content, not from the cache key: an id derived from the image
    # would claim two readings share geometry whenever they share a page, which
    # is the thing that needs proving.
    seg_id = segmentation_id(seg)
    pil = decode_image(image)

    # Crop first, synchronously: cropping is CPU-bound and shares one PIL image, so
    # there is nothing to overlap, and doing it up front keeps the index stable.
    crops: list[tuple[int, object, bytes]] = []
    members_of: list[int] = []          # segmented lines per strip, in crop order
    if lines_per_crop > 1:
        for group in strips(order_lines(seg), seg.lines, lines_per_crop):
            members = [seg.lines[i] for i in group]
            crop = crop_strip(pil, members, crop_scale, max_pixels)
            if crop is not None:
                box = crop_box(pil, members)
                strip = Line(order=0, bbox=list(box) if box else None, text="",
                             regions=[str(r) for r in (getattr(members[0], "regions", None) or [])])
                crops.append((len(crops), strip, _png_bytes(crop)))
                members_of.append(len(members))
    else:
        for position in order_lines(seg):
            ln = seg.lines[position]
            crop = crop_line(pil, ln)
            if crop is not None:
                crops.append((len(crops), ln, _png_bytes(crop)))
            elif given:
                crops.append((len(crops), ln, None))

    sem = asyncio.Semaphore(max(1, int(concurrency)))

    async def _one(idx: int, ln, png: bytes | None) -> tuple[int, object, str, float | None]:
        if png is None:          # a given line with nothing to crop
            return idx, ln, "", None
        async with sem:
            return (idx, ln, *_split_reading(await recognize_line(png, "image/png")))

    done = await asyncio.gather(*(_one(i, ln, png) for i, ln, png in crops))

    out_lines: list[Line] = []
    texts: list[str] = []
    confidences: list[float] = []
    for position, (_idx, ln, txt, conf) in enumerate(sorted(done, key=lambda r: r[0])):
        # ``order`` is the position in the **reading** order, not the index the
        # segmenter happened to emit. Keeping the segmenter's number here would
        # leave a consumer that sorts by ``order`` — the obvious thing to do with
        # a field of that name — reconstructing exactly the sequence this
        # function exists to replace.
        out_lines.append(Line(order=position, bbox=ln.bbox, baseline=ln.baseline,
                              text=txt, confidence=conf,
                              regions=[str(r) for r in (getattr(ln, "regions", None) or [])]))
        texts.append(txt)
        if conf is not None:
            confidences.append(conf)
    strip_report = None
    if lines_per_crop > 1:
        # How many lines each strip came back with, against how many were in it
        # (#186). A strip stays one Line with the union box, so a k±1 answer
        # puts no text on a wrong line box; it is counted, because k±1 is also
        # what a model that skipped or invented a line looks like.
        parts = [len([t for t in txt.splitlines() if t.strip()])
                 for _i, _ln, txt, _c in sorted(done, key=lambda r: r[0])]
        off = [i for i, (n, k) in enumerate(zip(parts, members_of)) if n != k]
        strip_report = {"lines_per_crop": lines_per_crop, "count": len(parts),
                        "lines": members_of, "parts": parts, "mismatched": off}
    return RecognitionResult(
        model=model_id, engine=engine, text="\n".join(texts), lines=out_lines,
        # The page's, as kraken gives it: the mean over the lines that have one.
        confidence=(sum(confidences) / len(confidences)) if confidences else None,
        timing_ms=int((time.perf_counter() - t0) * 1000),
        segmented_by=seg.segmented_by, segmentation_id=seg_id, version=__version__,
        strips=strip_report,
    )
