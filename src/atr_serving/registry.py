"""Model registry — loads ``config/models.yaml`` into typed ``ModelSpec`` objects.

The registry is the single source of truth the gateway exposes via ``/models``.
Clients (e.g. agentic_historian/model_selector.py) score script/lang/century
against this metadata to choose a model, then call ``/recognize`` with its id.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from atr_serving.contracts import DecoderLm
from atr_serving.weights import WeightsDigest

Engine = Literal["vllm", "trocr", "kraken", "party"]


class VramMeasurement(BaseModel):
    """What vLLM held for this model on a real launch, and under which conditions (#130).

    ``vram_mb`` is an input to arithmetic — :func:`atr_serving.manager.plan_gpu_budget`
    multiplies it by :data:`~atr_serving.manager.KV_HEADROOM` to size every launch.
    This is an observation. They are kept apart because a number somebody guessed
    and a number somebody measured have to be distinguishable at a glance, and
    until #130 they were not.

    **What a launch needs** (:meth:`needed_mib`) is three parts, and only one of
    them scales with the weights: the weights themselves, what vLLM holds besides
    weights and KV cache (activation peak, CUDA graphs, its own context — about
    4.7 GiB for a 4B Qwen3-VL on vLLM 0.11, about 2.1 GiB for a 4B Qwen3.5 on
    0.29, measured on idhefix 12.12.2026), and the KV cache one request of
    ``max_model_len`` tokens takes. That is why ``vram_mb`` is **not** the weights:
    a multiplier on the weights alone undersizes every model whose overhead is
    large. ``vram_mb`` is the planning number, and this block says whether it is
    large enough.

    **What ``total_mib`` is not.** ``nvidia-smi`` against a running vLLM reports
    what the process was *granted*, which the launcher computed itself. It is a
    cross-check, never an input.
    """

    #: ``nvidia-smi`` against the vLLM pid and its descendants once the model is
    #: warm. None for a measurement read from the journal of past launches.
    total_mib: int | None = None
    #: The checkpoint on the card, from vLLM's "Model loading took" line. None when
    #: the log carried no line this version knows how to read: a wording we cannot
    #: parse is not a licence to invent a split.
    weights_mib: int | None = None
    #: What was left for the KV cache at this ``max_model_len`` on that launch —
    #: what was left over, an upper bound on the need, not the need itself.
    kv_cache_mib: int | None = None
    #: The grant less weights less KV cache: ``gpu_memory_utilization`` x the card
    #: as vLLM counts it, minus the two above. Constant per model and vLLM
    #: version across launches at different utilisations, which is what makes it
    #: a property of the model rather than of one launch.
    overhead_mib: int | None = None
    #: The KV cache one request of ``max_model_len`` needs, as vLLM stated it when
    #: a launch came up short ("2.25 GiB KV cache is needed"). Only a failed launch
    #: says this; None means no launch of this model ever failed that way.
    kv_needed_mib: int | None = None
    #: The two settings without which the numbers above describe nothing
    #: repeatable. ``max_model_len`` decides the KV cache; the utilisation
    #: decides how much room there was for one.
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    #: The vLLM venv (``.venvs/<name>``) the launches ran in. The overhead belongs
    #: to it as much as to the model: the 4B Qwen3.5 went from 4.7 to 2.1 GiB with
    #: a vLLM. A model served from another venv since is no longer described here,
    #: and the launcher then does not hold it to these numbers (#294).
    vllm_venv: str | None = None
    #: The card's memory as vLLM counts it (44.45 GiB on an A40, less than
    #: ``nvidia-smi``'s 46068 MiB). The utilisation is a fraction of this.
    card_mib: int | None = None
    #: How many successful launches of this model the journal held. One launch is
    #: an anecdote; the overhead is trusted because it repeats.
    launches: int | None = None
    #: Where and when. An A40 measurement does not transfer to another card, and
    #: a merged checkpoint can be re-merged.
    host: str
    measured_at: str
    #: The card index the measurement ran on, for the same reason.
    gpu: int | None = None
    #: ``warm`` (a model loaded for the purpose) or ``journal`` (read back from
    #: the gateway's journal of launches that happened anyway).
    source: str | None = None
    #: Free text from the operator — a re-merge, a vLLM upgrade, anything that
    #: explains a number that does not match its neighbours.
    note: str | None = None

    def needed_mib(self, max_model_len: int | None = None) -> int | None:
        """The smallest grant a launch at ``max_model_len`` survives, or None.

        Weights + overhead + the stated KV need. Without a stated need the KV term
        is left out, so the figure is a floor a launch certainly needs, not one it
        certainly survives — :meth:`needed_is_complete` says which.

        ``max_model_len`` is the context the launch asks for; without it, the one
        the measurement was taken at. One request's KV cache grows with its
        tokens, so the stated need is scaled to it: 2304 MiB at 16384 tokens is
        1152 at 8192 (a 4B Qwen3-VL, 0.14 MiB a token at either length).
        """
        if self.weights_mib is None or self.overhead_mib is None:
            return None
        kv = self.kv_needed_mib or 0
        if kv and max_model_len and self.max_model_len:
            kv = math.ceil(kv * max_model_len / self.max_model_len)
        return self.weights_mib + self.overhead_mib + kv

    def needed_is_complete(self) -> bool:
        return self.needed_mib() is not None and self.kv_needed_mib is not None


class ModelSpec(BaseModel):
    id: str
    engine: Engine
    #: One line naming the weights, served by ``/models`` so a consumer can show
    #: something better than an id in a log or a menu. For an entry with a DOI it
    #: is the Zenodo record's title, **verbatim**: that is the one description
    #: nobody has to take on trust, and `scripts/audit_registry.py` compares the
    #: two on every run. Absent where there is no such source — an invented
    #: description is what #101 was about.
    description: str | None = None
    hf_repo: str | None = None
    zenodo_id: str | None = None
    # Weights on this box (a model we trained ourselves). Third accepted source
    # alongside hf_repo/zenodo_id; written to the gitignored overlay registry, see
    # atr_serving.overlay. The engine-side loading is #36.
    local_path: str | None = None
    # False = registered but not yet proven servable. The promotion gate (#36)
    # flips it after one successful recognition, so /models never advertises a
    # model the host cannot actually run (cf. #30/#31).
    enabled: bool = True
    # Why this host cannot run it, when the answer is known and specific. Absent
    # means the ordinary case — registered, not yet proven — which is what a
    # freshly trained model looks like before the promotion gate flips it.
    # Present, it is what a caller gets in the 404 instead of "see the registry
    # entry for why", which is a YAML file on a box they may not have (#132).
    disabled_reason: str | None = None
    base_model: str | None = None
    task: Literal["ocr", "htr"] = "ocr"
    #: How the gateway feeds the model (#186): ``page`` — the whole image in one
    #: call; ``line`` — kraken segments, one call per line; ``block`` — kraken
    #: segments, one call per ``lines_per_crop`` consecutive lines of a region,
    #: answered as one ``Line`` with the strip's box (no per-line geometry).
    #: The level belongs to the model, never to the call: a line-trained model
    #: reads blocks at CER 0.811 (#186), so it must not be selectable for one.
    level: Literal["page", "line", "block"] = "page"
    languages: list[str] = Field(default_factory=list)
    scripts: list[str] = Field(default_factory=list)
    centuries: list[int] = Field(default_factory=list)
    #: The planning number in MiB that every vLLM launch multiplies by
    #: ``manager.KV_HEADROOM`` (#127), or None when nobody has said (#214). It
    #: started as "the weights" and is not: a model needs its weights plus an
    #: overhead that does not scale with them plus a KV cache, so for a 4B
    #: Qwen3-VL on vLLM 0.11 the weights x 1.6 come up 1.9 GiB short (#130,
    #: :class:`VramMeasurement`). Until #214 the
    #: default was ``0``, and ``/models`` showed that 0 to every consumer while
    #: the arithmetic below already read ``<= 0`` as "no vram_mb in the registry":
    #: one field, two meanings, and each reader guessing which. A 0 read from a
    #: file is that legacy (the trainer wrote it for every registration before
    #: training-atr-models#225) and becomes None; a declared value is positive.
    vram_mb: int | None = Field(default=None, gt=0)
    #: The measurement behind ``vram_mb``, when there is one (#130). Absent means
    #: the value was estimated and never checked against a card — which is the
    #: honest reading of every entry written before this field existed, and the
    #: reason it defaults to None rather than to a plausible-looking record.
    #: ``scripts/measure_vram.py`` produces it; ``--check`` fails when a measured
    #: model has outgrown the budget its ``vram_mb`` buys it.
    vram_measured: VramMeasurement | None = None
    #: Tokens this model may generate per call. None = the level's default from
    #: settings. Declared per model because a page of Hebrew and a page of Kurrent
    #: are not the same length, and because a global that suits one of them
    #: silently truncates the other (#131).
    max_new_tokens: int | None = None
    #: Pixels one image may carry into this model. None = the level's training
    #: budget (``VLM_PIXEL_BUDGET``). Declared per model for the same reason
    #: ``max_new_tokens`` is: the budget belongs to the fine-tune, and serving at
    #: a different one is a silent distribution shift, not an error.
    max_pixels: int | None = None
    #: Block level only, and required there: k, the number of consecutive lines
    #: of a region read as one strip. It must be the k the model was trained on
    #: (6 for the xix block arms, training-atr-models#57) — another k measures
    #: something other than what was trained. A line on its own leaves a page
    #: model without context; a whole page leaves a letter too few pixels
    #: (training-atr-models#315, #317).
    lines_per_crop: int | None = Field(default=None, ge=2)
    #: Line or block level: enlarge every crop this many times before it is sent.
    #: None = native pixels. See ``pipeline.crop_strip`` for why a model that
    #: reads 16 px cells is helped by pixels that add no information.
    crop_scale: float | None = Field(default=None, gt=1.0, le=4.0)
    residency: Literal["pinned", "lazy"] = "lazy"
    gpu_affinity: int | None = None
    prompt: str | None = None  # optional VLM instruction; None = image-only (e.g. LightOnOCR)
    #: The venv under ``.venvs/`` whose ``vllm`` serves this model. None = the
    #: default, ``Settings.vllm_python``. Declared per model because one vLLM
    #: cannot serve every architecture on this box: Qwen3.5 needs vLLM >= 0.17
    #: with transformers 5, while the Qwen3-VL and LightOnOCR models are proven on
    #: 0.11 and moving them is an unmeasured change (#132).
    vllm_venv: str | None = None
    #: ``--max-num-seqs`` for this model's vLLM. None = vLLM's default (256).
    #: Hybrid models such as Qwen3.5 keep one Mamba-style state block per running
    #: sequence, allocated up front; at 256 they refuse to start on the share of
    #: the card this box can give them ("max_num_seqs (256) exceeds available
    #: Mamba cache blocks (130)", measured 2026-09-21). The gateway sends a
    #: handful of requests at a time, so a lower ceiling costs nothing here.
    max_num_seqs: int | None = Field(default=None, ge=1)
    #: Further ``vllm serve`` flags this model needs and no other does, e.g.
    #: Apertus 1.5's ``--chat-template-content-format string``. Never the flags
    #: the launcher owns (host, port, name, memory share): those are the
    #: manager's bookkeeping, and a registry entry overriding them would serve on
    #: a port or with a budget the manager does not know about.
    vllm_args: list[str] = Field(default_factory=list)
    #: Seconds a cold start may take before the gateway gives up. None = the
    #: box-wide ``vllm_startup_timeout_s``. Apertus 1.5 on idhefix needed ~10
    #: minutes the first time (2026-10-26): 16 GB over the research share at
    #: ~70 MB/s, then torch.compile and CUDA graphs. Raising the global value
    #: for one model would make every other failed start wait as long.
    startup_timeout_s: int | None = Field(default=None, gt=0)
    #: kraken only: the language model this recogniser may be decoded with (#309).
    #: Declaring it changes nothing by itself; a request has to ask for it with
    #: ``decoder=lm``. None = this model has none.
    decoder_lm: DecoderLm | None = None
    #: The weights' own identity, measured on the box that serves them (#200).
    #: ``zenodo_id`` carries a version; ``hf_repo`` and ``local_path`` do not, so
    #: without this a published reading can say nothing checkable about the
    #: weights behind every model we trained ourselves. Absent means nobody has
    #: measured these weights — not that they are unversioned, and never a digest
    #: over an empty file. ``scripts/measure_weights.py`` produces it and
    #: ``--check`` re-measures; a value that does not follow from the files it
    #: lists refuses to load, so a digest nobody took cannot reach a caller.
    weights_digest: WeightsDigest | None = None
    # Corpora this model was trained on, as DOIs or repository URLs. A model that
    # aggregates dozens of datasets cannot be checked for overlap with a test set
    # from its name or its score — only from this list. Optional, and empty for
    # every model registered before it existed, so absence means "not recorded",
    # never "trained on nothing".
    training_datasets: list[str] = Field(default_factory=list)

    @field_validator("vram_mb", mode="before")
    @classmethod
    def _zero_vram_is_unrecorded(cls, value: object) -> object:
        # "vram_mb: 0" in a file never meant zero MiB; it meant the writer had
        # no number. Read it as such, so every registration from before
        # training-atr-models#225 still loads and serves, without the 0.
        return None if value == 0 else value

    @model_validator(mode="after")
    def _check_source(self) -> "ModelSpec":
        if not self.hf_repo and not self.zenodo_id and not self.local_path:
            raise ValueError(
                f"model '{self.id}': needs one of hf_repo, zenodo_id or local_path"
            )
        return self

    @model_validator(mode="after")
    def _check_decoder_lm(self) -> ModelSpec:
        if self.decoder_lm is not None and self.engine != "kraken":
            raise ValueError(f"model '{self.id}': decoder_lm is only served for engine kraken")
        return self

    @model_validator(mode="after")
    def _check_strips(self) -> ModelSpec:
        if self.level == "block":
            if self.engine != "vllm":
                raise ValueError(f"model '{self.id}': level block is only served for engine vllm")
            if self.lines_per_crop is None:
                raise ValueError(
                    f"model '{self.id}': level block needs lines_per_crop — the k it was "
                    "trained on (6 for the xix block arms)")
        elif self.lines_per_crop is not None:
            raise ValueError(f"model '{self.id}': lines_per_crop is only meaningful at level block")
        if self.crop_scale is not None:
            if self.level == "page":
                raise ValueError(
                    f"model '{self.id}': crop_scale is only meaningful at level line or block")
            if self.engine != "vllm":
                raise ValueError(f"model '{self.id}': crop_scale is only served for engine vllm")
        return self

    @model_validator(mode="after")
    def _check_vllm_venv(self) -> ModelSpec:
        if self.engine != "vllm":
            for field in ("vllm_venv", "max_num_seqs", "startup_timeout_s"):
                if getattr(self, field) is not None:
                    raise ValueError(
                        f"model '{self.id}': {field} is only meaningful for engine vllm"
                    )
            if self.vllm_args:
                raise ValueError(
                    f"model '{self.id}': vllm_args is only meaningful for engine vllm"
                )
        owned = {a.split("=", 1)[0] for a in self.vllm_args} & _LAUNCHER_OWNED_ARGS
        if owned:
            raise ValueError(
                f"model '{self.id}': vllm_args may not set {sorted(owned)}; "
                "the launcher sets those itself"
            )
        if self.vllm_venv is None:
            return self
        # A directory name under .venvs/, nothing that could climb out of it.
        if not _VENV_NAME.fullmatch(self.vllm_venv) or self.vllm_venv in {".", ".."}:
            raise ValueError(
                f"model '{self.id}': vllm_venv {self.vllm_venv!r} must be a directory "
                "name under .venvs/ (letters, digits, '.', '_', '-')"
            )
        return self


_VENV_NAME = re.compile(r"[A-Za-z0-9._-]+")
_LAUNCHER_OWNED_ARGS = frozenset({
    "--host", "--port", "--served-model-name", "--gpu-memory-utilization",
})


class Registry:
    """In-memory view of the model registry, keyed by id."""

    def __init__(self, specs: list[ModelSpec]) -> None:
        self._by_id: dict[str, ModelSpec] = {}
        for spec in specs:
            if spec.id in self._by_id:
                raise ValueError(f"duplicate model id in registry: {spec.id}")
            self._by_id[spec.id] = spec

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._by_id

    def get(self, model_id: str) -> ModelSpec | None:
        return self._by_id.get(model_id)

    def all(self) -> list[ModelSpec]:
        return list(self._by_id.values())

    def by_engine(self, engine: Engine) -> list[ModelSpec]:
        return [s for s in self._by_id.values() if s.engine == engine]


def load_registry(path: str | Path) -> Registry:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"models config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("models", [])
    if not isinstance(entries, list):
        raise ValueError(f"{path}: top-level 'models' must be a list")
    specs = [ModelSpec(**entry) for entry in entries]
    return Registry(specs)
