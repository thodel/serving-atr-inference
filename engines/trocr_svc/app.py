"""
ATR TrOCR Engine — FastAPI service for medieval/Kurrent/Latin OCR via TrOCR.
"""
import math
import os
import socket
import threading
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from PIL import Image
import torch
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from loguru import logger
from io import BytesIO
from typing import Any
from pydantic import BaseModel

app = FastAPI(title="ATR TrOCR Engine", version="0.1.0")

CACHE_DIR = Path(__file__).resolve().parent / "models_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Lazy-loaded model state
_resident_model_id: str | None = None
_resident_model: VisionEncoderDecoderModel | None = None
_processor: Any = None
# One inference at a time, model swap included. The handler hands the work to
# the threadpool (#95), so two requests can now reach _recognize_one together;
# without the lock one could swap the resident model out from under the
# other, or two models could sit on the card at once. The one GPU serialises
# inference anyway — the lock only makes that explicit and safe.
_model_lock = threading.Lock()

# Available model IDs
TROCR_MODELS = [
    "dh-unibe/trocr-medieval-escriptmask",
    "dh-unibe/trocr-kurrent-XVI-XVII",
    "dh-unibe/trocr-essoins-middle-latin",
    # 19th-century German Kurrent. Appended rather than inserted: _WARM_MODEL is
    # TROCR_MODELS[0], so the warm-up choice stays where it was.
    "dh-unibe/trocr-kurrent",
]

#: Hub owners whose repos this service loads without being listed above. The
#: gateway sends a registry entry's ``hf_repo`` (src/atr_serving/api/routes.py,
#: ``trocr_ref``), so a model published to one of these owners needs only its
#: entry in config/models.yaml, not a change here.
HUB_OWNERS = tuple(
    o.strip() for o in os.getenv("TROCR_HUB_OWNERS", "dh-unibe").split(",") if o.strip()
)

#: What a model directory must hold for ``from_pretrained`` to load it: the
#: trainer's register stage copies exactly these (training-atr-models#37).
_MODEL_DIR_FILES = ("config.json", "preprocessor_config.json")


class UnknownModel(ValueError):
    """A reference this service will not load, with the reason for the caller."""


def model_source(model: str) -> str:
    """A model reference from the gateway → what ``from_pretrained`` gets.

    Three kinds are accepted (training-atr-models#37, T5):

    * an id in :data:`TROCR_MODELS`;
    * a **local directory**, the ``local_path`` the gateway sends for a model
      trained on asteraix and registered on the share. A trained model has no
      hub repo until someone publishes it, which is why it arrives as a path;
    * a hub repo of one of :data:`HUB_OWNERS`.

    A reference that is plainly a path but names nothing is an error with the
    host name in it, as in ``atr_serving.kraken_loader.resolve_weights``: with the
    registry on the share, a mount that differs between trainer and server
    looks exactly like this.
    """
    if model in TROCR_MODELS:
        return model
    if model.startswith(("/", "~")):
        path = Path(model).expanduser()
        if not path.is_dir():
            raise UnknownModel(
                f"{path} does not exist on {socket.gethostname()}. A registered "
                "model's local_path must name its directory on the machine that "
                "serves it; the shared registry needs the share mounted at the same "
                "path on the trainer and here.")
        missing = [f for f in _MODEL_DIR_FILES if not (path / f).is_file()]
        if missing:
            raise UnknownModel(
                f"{path} holds no {', '.join(missing)}: not a TrOCR model directory.")
        return str(path)
    owner, _, name = model.partition("/")
    if name and "/" not in name and owner in HUB_OWNERS:
        return model
    raise UnknownModel(
        f"Unknown model '{model}'. Available: {TROCR_MODELS}, a registered model "
        f"directory, or a hub repo of {', '.join(HUB_OWNERS) or 'no owner'}.")


def _resolve_model(hf_repo: str) -> tuple[VisionEncoderDecoderModel, Any]:
    """Load a TrOCR model + processor from a hub repo (downloaded once into
    :data:`CACHE_DIR`) or from a local model directory."""
    logger.info(f"Loading TrOCR model: {hf_repo}")
    model = VisionEncoderDecoderModel.from_pretrained(
        hf_repo, cache_dir=CACHE_DIR
    )
    # TrOCRProcessor, not AutoProcessor: AutoProcessor infers the class from the
    # repo's config.json `processor_class`, and falls back to a bare tokenizer when
    # that key is absent. dh-unibe/trocr-essoins-middle-latin omits it, so it
    # resolved to RobertaTokenizer and every request died in processor(images=…)
    # with "You need to specify either `text` or `text_target`". This service only
    # ever serves TrOCR models, so name the class instead of letting it be guessed.
    processor = TrOCRProcessor.from_pretrained(hf_repo, cache_dir=CACHE_DIR)
    if torch.cuda.is_available():
        model = model.cuda()
        logger.info("Model moved to CUDA")
    else:
        logger.info("CUDA not available; running on CPU")
    return model, processor


def _run_recognition(
    model: VisionEncoderDecoderModel, processor: Any, image: Image.Image
) -> tuple[str, float | None]:
    """Run OCR on a single PIL Image: ``(text, confidence)``.

    The confidence is the mean probability of the tokens generated for the
    text (escriptorium#32), from the scores ``generate`` keeps when asked. This
    service used to answer a fixed 0.95 for every line, which the gateway then
    dropped: a number that never changes is no confidence at all.
    """
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.cuda() if torch.cuda.is_available() else v for k, v in inputs.items()}
    outputs = model.generate(**inputs, output_scores=True, return_dict_in_generate=True)
    text = processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
    return text, _confidence(model, processor, outputs)


def _confidence(model: Any, processor: Any, outputs: Any) -> float | None:
    """Mean ``exp(logprob)`` over the text's tokens, or ``None``.

    With beam search (the dh-unibe models use 4 beams) each step's scores
    belong to the beam that was live then; ``beam_indices`` follows the winning
    sequence back through them, and the scores are already log-probabilities.
    Greedy decoding keeps raw logits, which need normalising. Special tokens
    (start, end, padding) are not text and are left out, so a one-word line is
    judged by its word, not by how sure the model was that it ended.

    Never raises: a confidence that cannot be computed is ``None``, and the line
    keeps its text.
    """
    try:
        beams = getattr(outputs, "beam_indices", None)
        scores = model.compute_transition_scores(
            outputs.sequences, outputs.scores, beams, normalize_logits=beams is None)
        row = scores[0].tolist()
        tokens = outputs.sequences[0, 1:1 + len(row)].tolist()
        special = set(getattr(processor.tokenizer, "all_special_ids", []) or [])
        probs = [math.exp(lp) for tok, lp in zip(tokens, row)
                 if tok not in special and math.isfinite(lp)]
    except Exception as exc:  # noqa: BLE001 - the text stands without a number
        logger.warning("no confidence for this line: {}", exc)
        return None
    return sum(probs) / len(probs) if probs else None


# ---------------------------------------------------------------------------
# Health / info endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return JSONResponse({
        "status": "ok",
        "model_loaded": _resident_model_id is not None,
        "model_id": _resident_model_id,
    })


@app.get("/models")
async def list_models():
    """Return the available TrOCR model IDs."""
    return JSONResponse({"models": TROCR_MODELS})


# ---------------------------------------------------------------------------
# Segmentation (pass-through — this engine does not bundle kraken)
# ---------------------------------------------------------------------------

class BBox(BaseModel):
    x0: int
    y0: int
    x1: int
    y1: int


class Line(BaseModel):
    baseline: BBox
    polygon: list[list[int]]
    text: str
    confidence: float | None


class SegmentResponse(BaseModel):
    lines: list
    image_width: int
    image_height: int


@app.post("/segment")
async def segment(file: UploadFile = File(...)):
    """
    Segmentation is best-effort without kraken.
    Returns an empty line list with image dimensions.
    """
    contents = await file.read()
    try:
        img = Image.open(BytesIO(contents))
        width, height = img.size
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not open image: {e}")

    logger.info(
        f"/segment: segmentation is best-effort without kraken "
        f"(image {width}x{height})"
    )
    return SegmentResponse(lines=[], image_width=width, image_height=height)


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------

class RecognitionResult(BaseModel):
    text: str
    confidence: float | None
    model: str
    lines: list[Line]


def _recognize_one(model_id: str, image: Image.Image) -> tuple[str, float | None]:
    """Synchronous single-image inference. Runs on the threadpool so it never
    blocks the ASGI event loop — a blocking call in an ``async def`` handler
    serialises every request on that loop, which is the whole bug in #95.
    Holds :data:`_model_lock` from the model check to the end of inference."""
    global _resident_model_id, _resident_model, _processor
    with _model_lock:
        if model_id != _resident_model_id or _resident_model is None:
            _resident_model, _processor = _resolve_model(model_id)
            _resident_model_id = model_id
        return _run_recognition(_resident_model, _processor, image)


@app.post("/recognize")
async def recognize(
    model: str = Form(...),
    file: UploadFile = File(...),
):
    """
    Recognise text in an image using the specified TrOCR model.
    """
    try:
        source = model_source(model)
    except UnknownModel as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    contents = await file.read()
    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not open image: {e}")

    logger.info(f"/recognize: running inference with model={model}")
    # run_in_threadpool moves _recognize_one to a thread, so the event loop is
    # free to handle other requests while the GPU works (#95, step 1).
    text, confidence = await run_in_threadpool(_recognize_one, source, image)

    line = Line(
        baseline=BBox(x0=0, y0=0, x1=0, y1=0),
        polygon=[[0, 0], [0, 0], [0, 0], [0, 0]],
        text=text,
        confidence=confidence,
    )
    return RecognitionResult(
        text=text,
        confidence=confidence,
        model=model,
        lines=[line],
    )


@app.post("/ocr")
async def ocr(
    model: str = Form(...),
    file: UploadFile = File(...),
):
    """Alias for /recognize."""
    return await recognize(model=model, file=file)


# ---------------------------------------------------------------------------
# Startup log
# ---------------------------------------------------------------------------

# Warm-up model: load the first-listed model at startup so the first production
# request does not pay download + load latency. Cold-starting on a first request
# is what caused the gateway timeout for ``trocr-medieval-escriptmask`` in #30.
# The other two models are lazy (load on first use); 1.5 GB VRAM for the warm
# model is an acceptable fixed cost vs. a potential gateway timeout per request.
_WARM_MODEL = TROCR_MODELS[0]


@app.on_event("startup")
async def _warmup():
    global _resident_model_id, _resident_model, _processor
    try:
        logger.info("Warm-up: pre-loading {} ...", _WARM_MODEL)
        _resident_model, _processor = _resolve_model(_WARM_MODEL)
        _resident_model_id = _WARM_MODEL
        logger.success("Warm-up done: {} resident", _WARM_MODEL)
    except Exception as exc:  # noqa: BLE001 — keep the service up; /health reports the state
        logger.warning("Warm-up of {} failed (models will load on first request): {}", _WARM_MODEL, exc)


logger.info("ATR TrOCR Engine initialising — listening on 127.0.0.1:8202")