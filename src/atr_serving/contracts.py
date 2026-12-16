"""Recognition wire contracts — **pydantic only, zero heavy deps**.

This module is imported by both the gateway and the per-engine services. It must
NOT import the registry / yaml / httpx, so an engine venv can use it with only
pydantic on the path (via PYTHONPATH=…/src). The gateway re-exports these from
``atr_serving.api.schemas`` for backward compatibility.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class Line(BaseModel):
    order: int
    baseline: list[list[float]] | None = None  # [[x0,y0],[x1,y1],...]
    bbox: list[float] | None = None            # [x0,y0,x1,y1]
    #: The line's polygon, ``[[x,y],...]``. Optional: what a segmenter or a
    #: Transkribus PAGE file draws around the line, so a recogniser given the
    #: lines reads exactly that area instead of the bbox around it.
    boundary: list[list[float]] | None = None
    text: str | None = None
    confidence: float | None = None
    #: Ids of the regions this line sits in, from the segmenter. A line in a
    #: margin and a line in the body are the same kind of object to a recogniser
    #: and different things in a document; without this the page is one flat list
    #: and a marginal note lands mid-sentence.
    regions: list[str] = Field(default_factory=list)


class Region(BaseModel):
    """A block the segmenter found: a text area, a margin, a header."""

    id: str
    type: str = "text"
    bbox: list[float] | None = None            # [x0,y0,x1,y1]


class SegmentResponse(BaseModel):
    lines: list[Line]
    segmented_by: str
    #: Short id of this geometry (#205). Set by the gateway, which is where the
    #: segmentation is shared; an engine answering ``/segment`` directly leaves
    #: it empty, and the gateway fills it in from the content.
    segmentation_id: str | None = None
    regions: list[Region] = Field(default_factory=list)
    #: The segmenter's own reading order, as indices into ``lines``. kraken
    #: computes one and this pipeline threw it away; a segmenter that offers none
    #: leaves this empty and the caller falls back to region order.
    reading_order: list[int] = Field(default_factory=list)


class DecoderLmSource(BaseModel):
    """One character language model for kraken's decoder (#309)."""

    #: On the host that runs the kraken engine. See ``kraken_svc/lm/textfile.py``.
    path: str
    #: Of the file. The engine refuses one that differs, and a reading names it:
    #: the model's id says nothing about the language model it was read with.
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    #: n of the n-gram.
    order: int = Field(ge=1, le=14)
    #: This model's share when two are mixed; the shares add up to 1.
    weight: float = Field(default=1.0, gt=0, le=1)


class DecoderLm(BaseModel):
    """How a kraken model is read with a language model (#309).

    A property of the recogniser, set on validation pages once: another kraken
    model needs its own text, weights and beam. Never defaults, for that reason.
    """

    sources: list[DecoderLmSource] = Field(min_length=1, max_length=2)
    #: Weight of log P(text) against log P(image).
    alpha: float = Field(gt=0)
    #: Added per character; without it a language model shortens the line.
    beta: float
    beam: int = Field(ge=1, le=1024)

    @model_validator(mode="after")
    def _shares_add_up(self) -> DecoderLm:
        total = sum(s.weight for s in self.sources)
        if abs(total - 1) > 1e-6:
            raise ValueError(f"the weights of the sources add up to {total:g}, not 1")
        return self


class DecoderLmUsed(BaseModel):
    """What a reading was decoded with. Two readings of one model on one page
    differ when one of them used a language model, and nothing else says so."""

    #: sha256 of the files, in the order of the registry entry.
    sha256: list[str]
    order: list[int]
    weight: list[float]
    alpha: float
    beta: float
    beam: int

    @classmethod
    def of(cls, lm: DecoderLm) -> DecoderLmUsed:
        return cls(sha256=[s.sha256 for s in lm.sources], order=[s.order for s in lm.sources],
                   weight=[s.weight for s in lm.sources], alpha=lm.alpha, beta=lm.beta, beam=lm.beam)


class SecondOpinion(BaseModel):
    """A parallel transcription from another engine, attached to a result.

    Deliberately **not** a nested ``RecognitionResult``: a second opinion cannot
    carry a second opinion of its own, and flattening it here keeps that
    impossible rather than merely unused.

    ``error`` carries an engine failure instead of raising. A second opinion is
    an addition to the answer, never a precondition for it — if party is down,
    the caller still gets the transcription it asked for, plus the reason the
    extra one is missing.
    """

    engine: str
    model: str
    text: str = ""
    lines: list[Line] = Field(default_factory=list)
    confidence: float | None = None
    timing_ms: int = 0
    error: str | None = None


class RecognitionResult(BaseModel):
    model: str
    engine: str
    text: str
    lines: list[Line] = Field(default_factory=list)
    confidence: float | None = None
    timing_ms: int = 0
    segmented_by: str | None = None
    #: Short id of the **line geometry** this reading was made from (#205).
    #:
    #: Two readings carry the same id if and only if they sat on the same lines,
    #: which is what decides whether comparing them *per line* means anything.
    #: ``None`` says these lines did not come from a shared segmentation — which
    #: is a different fact from "from a different one", and is the honest answer
    #: for an engine that segments inside itself (kraken's ``/ocr``) or does not
    #: segment at all (party, a page-level vLLM). Reported rather than filled in,
    #: because it is the measurement the open decision in #205 needs.
    segmentation_id: str | None = None
    version: str
    #: The model stopped because it hit the token ceiling, not because the text
    #: ended. Page-level generation makes this reachable: a page is many times
    #: more output than a line, and the default budget is sized for a line.
    #:
    #: It has to be reported rather than inferred. A truncated reading comes back
    #: as an ordinary 200 whose text ends mid-sentence — indistinguishable, from
    #: outside, from a model that read a short page or gave up, and the natural
    #: response to the wrong diagnosis (a better prompt, a different model) does
    #: not help. Raising the ceiling does.
    truncated: bool = False
    #: Only for a model read in strips (``lines_per_crop`` > 1, #186): per strip,
    #: the segmented lines in it and the lines its reading came back with, and
    #: the strips where the two differ. None for every other reading.
    strips: dict | None = None
    #: Set when the text was decoded with a language model (#309). None: it was
    #: not, which is the ordinary case. ``confidence`` is then not comparable
    #: with a reading without one (``kraken_svc/lm/decoder.py``).
    decoder_lm: DecoderLmUsed | None = None
    #: Party runs on every image (config/models.yaml), so every result can carry
    #: its reading alongside the requested engine's. None when the second opinion
    #: is switched off, or when party *is* the requested engine.
    second_opinion: SecondOpinion | None = None


class OcrResponse(BaseModel):
    """Minimal shape consumed by agentic_historian's ``KrakenResult``.

    ``lines`` (#21) is the number of lines recognition actually produced. It lets a
    caller tell a legitimately blank page (200, ``text=""``, ``lines=0``) apart from
    a failure — an unknown model is a 404 and an engine problem a 502, so an empty
    ``text`` is never a silent error. ``KrakenResult`` maps fields explicitly
    (``data.get(...)``), so the extra key is ignored by existing clients.
    """

    text: str
    confidence: float = 0.0
    model: str
    version: str
    lines: int = 0
    #: See RecognitionResult.decoder_lm. Absent from the response unless set.
    decoder_lm: DecoderLmUsed | None = None
    #: See RecognitionResult.second_opinion. KrakenResult maps fields explicitly,
    #: so the extra key is ignored by existing clients.
    second_opinion: SecondOpinion | None = None
