#!/usr/bin/env python3
"""Bake each vLLM LoRA adapter into its base -> a full local model.

Why: the Qwen3-VL / LightOnOCR fine-tunes are LoRA adapters whose adaptation
includes the **vision tower**. vLLM 0.11 only supports LoRA on the language model
("only supports adding LoRA to language model" -> AssertionError in the ViT during
profile_run). Merging produces a normal full model that vLLM serves without any
LoRA machinery, preserving both vision and language adaptation.

Output: <vllm_merged_dir>/<model_id>/  (Settings.vllm_merged_dir, default
~/atr-cache/vllm-merged). The ModelManager's launcher serves that dir if present.
What a launch of the merged model needs goes into its registration as `vram_mb`
(#216, #294), which is what sizes it; a registration this script cannot write gets
the line to add by hand.

What is merged is what the gateway reads (#219): the tracked registry and the
shared `trained/`, plus the retired overlay only when `ATR_MODELS_OVERLAY` names
it, exactly as the gateway. A merge for an id nothing serves has no consumer.

Run in a venv with torch + transformers + peft — but **which** venv is not a
detail. peft writes its own version into `adapter_config.json`, and reading an
adapter with an older peft than wrote it fails deep inside `LoraConfig` with an
`AttributeError` that names neither peft nor the version. The vLLM venv is the
right one for adapters pulled from elsewhere; an adapter *this box trained* was
written by the training venv's peft, which is usually the newer of the two.

    .venvs/vllm/bin/python scripts/merge_loras.py --list     # what is mergeable
    .venvs/vllm/bin/python scripts/merge_loras.py --only qwen3vl-8b-hebrew
    .venvs/vlm-train/bin/python scripts/merge_loras.py --only <our own model>

The preflight below answers "which venv" before anything heavy is loaded, so the
question is asked by the tool rather than by a failure ten minutes in.

Honors HF_HOME (source weights) — set it in the shell first (`. ./.env`).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import math
import os
import socket
import sys
import uuid
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atr_serving.config import get_settings  # noqa: E402
from atr_serving.registry import ModelSpec, Registry, load_registry  # noqa: E402
from atr_serving.shared_registry import TRAINED_DIRNAME, combine, read_trained  # noqa: E402
from atr_serving.overlay import load_overlay  # noqa: E402


# ── is what is on disk actually servable? ────────────────────────────────────
#
# The skip check used to be `any(out.glob("config.json"))`, and on 2026-09-14 that
# was not enough. merge_one writes in three steps — weights, then processor, then
# the DONE line — and the run died between the second and the third:
#
#     config.json  generation_config.json  model-0000{1,2}-of-00002.safetensors
#     model.safetensors.index.json                       8.3 GB, and no tokenizer
#
# Which is a directory that has a config.json, is therefore "already merged",
# is therefore skipped on every retry, and is therefore served by
# resolve_model_path — to a vLLM that has no tokenizer to load. The weights were
# correct. Nothing anywhere said the rest was missing.
#
# So completeness is now a property of the file set, not of one filename.

#: What a served model needs, as (kind, matching globs). A model is complete when
#: every kind is present. Several globs per kind because the layout differs by
#: model family — `preprocessor_config.json` for the older processors,
#: `processor_config.json` for the combined ones.
REQUIRED_ARTIFACTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("config", ("config.json",)),
    ("weights", ("*.safetensors", "*.bin")),
    ("tokenizer", ("tokenizer.json", "tokenizer_config.json", "tokenizer.model",
                   "vocab.json", "spiece.model")),
    ("processor", ("preprocessor_config.json", "processor_config.json",
                   "image_processor_config.json")),
)


def missing_artifacts(present: list[str],
                      required=REQUIRED_ARTIFACTS) -> list[str]:
    """Which kinds of file a merged directory is missing, given its file names.

    Takes names rather than a path so the rule is testable without a filesystem —
    and so the exact listing from the incident can be a regression case.
    """
    from fnmatch import fnmatch

    names = [Path(n).name for n in present]
    return [
        kind for kind, globs in required
        if not any(fnmatch(n, g) for n in names for g in globs)
    ]


def merged_state(out_dir: Path) -> tuple[bool, list[str]]:
    """``(exists, missing kinds)`` for a merged output directory.

    ``exists`` is about the directory, ``missing`` about whether serving it could
    work. A directory that exists and is missing nothing is the only one worth
    skipping.
    """
    if not out_dir.is_dir():
        return False, []
    return True, missing_artifacts([p.name for p in out_dir.iterdir() if p.is_file()])


# ── preflight ────────────────────────────────────────────────────────────────
#
# Everything here runs BEFORE the base model is loaded, because loading it is the
# expensive part and none of these failures need it. The three checks are the
# three ways a merge is doomed before it starts, and each was met in the field:
#
#   peft too old         adapter_config.json carries `peft_version`; reading it
#                        with an older peft dies as AttributeError("'list' object
#                        has no attribute 'keys'") — a message that names neither
#                        peft nor a version, after a 26-second base load.
#   architecture unknown  transformers refuses a `model_type` it has no code for.
#                        Its own advice ("upgrade transformers") is only half the
#                        story: see the vLLM check below.
#   vLLM cannot serve it  the merge would succeed and produce ~9 GB that this box
#                        can never load. Cheap to know first, expensive to learn
#                        afterwards.
#
# The checks are pure functions over metadata so they are testable without torch,
# a GPU, or a 9 GB download. A check that cannot gather its input reports nothing
# rather than guessing — a preflight that blocks a merge it was unsure about is
# worse than no preflight, because it gets switched off.


@dataclass(frozen=True)
class Blocker:
    """One reason this merge should not proceed, or is not worth proceeding."""

    #: True = the merge will fail. False = it will succeed and be useless here.
    fatal: bool
    text: str

    def __str__(self) -> str:
        return ("BLOCKED: " if self.fatal else "WARNING: ") + self.text


def _version_tuple(v: str | None) -> tuple[int, ...]:
    """Leading numeric components of a version, ('0.20.0' -> (0, 20, 0)).

    Stops at the first non-numeric part, so '0.17.1.dev0' compares as (0, 17, 1)
    rather than raising. Returns () for anything unparsable, which every caller
    reads as "do not know" and therefore "do not block".
    """
    out: list[int] = []
    for part in (v or "").split("."):
        if not part.isdigit():
            break
        out.append(int(part))
    return tuple(out)


def peft_blocker(adapter_version: str | None, installed: str | None) -> Blocker | None:
    """Fatal when the installed peft is older than the one that wrote the adapter.

    Newer peft adds config fields (``target_parameters``, ``monteclora_config``,
    ``velora_config`` …) that older peft parses into the wrong shape. Equal or
    newer is fine; unknown on either side is not a reason to stop.
    """
    want, have = _version_tuple(adapter_version), _version_tuple(installed)
    if not want or not have or have >= want:
        return None
    return Blocker(True, (
        f"this venv has peft {installed}, but the adapter was written by peft "
        f"{adapter_version}. The newer fields in its adapter_config.json are read "
        f"into the wrong shape by {installed}, and the merge fails with an "
        f"AttributeError that names neither peft nor a version.\n"
        f"    Merge in a venv whose peft is >= {adapter_version}. asteraix's .venvs/vlm-train "
        f"wrote the adapter; on idhefix, upgrade peft in .venvs/vlm-train "
        f"(TMPDIR=/tmp .venvs/vlm-train/bin/pip install 'peft>={adapter_version}') "
        f"or use a venv that already has it."
    ))


def transformers_blocker(model_type: str | None, known_types, installed: str | None,
                         has_remote_code: bool = False) -> Blocker | None:
    """Fatal when this transformers has no code for the base's architecture.

    ``has_remote_code`` is the escape hatch and it is narrow: it holds only when
    the base repo ships an ``auto_map``. Without one there is no remote code to
    trust, and `trust_remote_code=True` changes nothing — which is worth saying,
    because it is the first thing anyone tries.
    """
    if not model_type or not known_types or model_type in known_types:
        return None
    if has_remote_code:
        return None
    return Blocker(True, (
        f"transformers {installed} in this venv has no implementation of model type "
        f"{model_type!r}, so the base cannot be loaded at all.\n"
        f"    The base ships no auto_map either, so trust_remote_code does not help "
        f"— this needs a transformers that supports {model_type!r} natively. Check "
        f"the vLLM support for it first (see below); a merge that nothing can serve "
        f"is ~9 GB spent for nothing."
    ))


def vllm_blocker(architectures, supported_archs) -> Blocker | None:
    """Warn when vLLM here cannot serve what the merge would produce.

    Not fatal: merging for a vLLM that is not installed in *this* venv, or for an
    upgrade that is planned, is legitimate. But it is the difference between a
    useful artifact and 9 GB of disk, and the caller deserves to decide knowingly.
    """
    if not architectures or not supported_archs:
        return None
    if any(a in supported_archs for a in architectures):
        return None
    return Blocker(False, (
        f"the vLLM in this venv does not list {', '.join(architectures)} among its "
        f"supported architectures. The merge will succeed and the result will still "
        f"not load here.\n"
        f"    Serving it needs a vLLM that knows this architecture — and on idhefix "
        f"a newer vLLM needs a newer driver (engines/vllm/requirements.txt)."
    ))


def _base_config(base_model: str) -> dict:
    """The base's raw config.json, WITHOUT requiring its architecture to be known.

    ``AutoConfig.from_pretrained`` is what fails on an unknown ``model_type``;
    ``get_config_dict`` just reads the JSON, which is the whole point — the
    preflight has to be able to describe a model it cannot load.
    """
    from transformers import PretrainedConfig

    cfg, _ = PretrainedConfig.get_config_dict(base_model)
    return cfg or {}


def _base_config_quietly(base_model: str) -> dict:
    """``_base_config`` that answers {} instead of raising — no renaming then."""
    try:
        return _base_config(base_model)
    except Exception:  # noqa: BLE001
        return {}


def _adapter_config(adapter: str) -> dict:
    """The adapter's ``adapter_config.json``, from a local path or the hub."""
    import json

    local = Path(adapter) / "adapter_config.json"
    if local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download

    return json.loads(
        Path(hf_hub_download(adapter, "adapter_config.json")).read_text(encoding="utf-8")
    )


def _supported_archs() -> set[str]:
    """What the vLLM in this venv can serve; empty when vLLM is not installed.

    Empty means "not checked", never "supports nothing" — merge_loras is meant to
    be runnable from the training venv, which has no vLLM at all.
    """
    try:
        from vllm.model_executor.models.registry import ModelRegistry
    except Exception:  # noqa: BLE001 - absence is a normal state here
        return set()
    try:
        return set(ModelRegistry.get_supported_archs())
    except Exception:  # noqa: BLE001
        return set()


def local_adapter_blocker(adapter: str) -> Blocker | None:
    """Fatal when the adapter is a local path with no ``adapter_config.json``.

    Met on 14.10.2026: four registrations whose ``local_path`` had no adapter in
    it. ``_adapter_config`` fell through to the hub, whose "Repo id must be in
    the form …" read as "not checked", and each one then loaded the 8B base
    (the first after a 17 GB download) to fail on the missing file. The check
    is a stat; it belongs before anything is imported.

    A hub id is not a path and is left to the download. A relative path is not
    judged here either — the registry refuses it before this script sees it.
    """
    path = Path(adapter)
    if not path.is_absolute() or (path / "adapter_config.json").is_file():
        return None
    what = "has no adapter_config.json in it" if path.is_dir() else "does not exist"
    return Blocker(True, (
        f"adapter directory {path} {what}, so there is nothing to merge. The "
        "registration names weights that are not there (moved, purged, or never "
        "written); fix the registration or withdraw it."
    ))


def preflight(spec) -> list[Blocker]:
    """Everything knowable about this merge before the first gigabyte is read.

    Never raises: a preflight that fails on its own metadata fetch would turn a
    working merge into a broken one. What it could not check, it does not report.
    """
    blockers: list[Blocker] = []

    # First and alone: without an adapter nothing below has anything to say,
    # and this one needs no import.
    if (b := local_adapter_blocker(adapter_of(spec))):
        return [b]

    try:
        import peft
        installed_peft = peft.__version__
    except Exception:  # noqa: BLE001
        installed_peft = None
    try:
        adapter_cfg = _adapter_config(adapter_of(spec))
    except Exception as exc:  # noqa: BLE001
        print(f"[{spec.id}] preflight: adapter config unavailable ({exc}) — not checked")
        adapter_cfg = {}
    if (b := peft_blocker(adapter_cfg.get("peft_version"), installed_peft)):
        blockers.append(b)

    try:
        import transformers
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
        installed_tf, known = transformers.__version__, set(CONFIG_MAPPING_NAMES)
    except Exception:  # noqa: BLE001
        installed_tf, known = None, set()
    try:
        base_cfg = _base_config(spec.base_model)
    except Exception as exc:  # noqa: BLE001
        print(f"[{spec.id}] preflight: base config unavailable ({exc}) — not checked")
        base_cfg = {}
    if (b := transformers_blocker(base_cfg.get("model_type"), known, installed_tf,
                                  has_remote_code=bool(base_cfg.get("auto_map")))):
        blockers.append(b)

    if (b := vllm_blocker(base_cfg.get("architectures") or [], _supported_archs())):
        blockers.append(b)

    return blockers


def adapter_of(spec) -> str:
    """Where this model's LoRA adapter lives.

    ``local_path`` first, so an adapter the training service produced here merges
    exactly like one pulled from the hub — otherwise a model we trained could
    never be served, which is the loop docs/VLM_TRAINING.md closes.
    """
    return spec.local_path or spec.hf_repo


def spec_for_adapter(model_id: str, adapter: Path, registered: list[ModelSpec]) -> ModelSpec:
    """The model to merge when its adapter is named on the command line (#182).

    A registered model keeps its entry and only takes its adapter from ``adapter``:
    an entry that names a hub repo can be measured before anything is uploaded.
    One the registry does not know yet is described by the adapter itself.
    ``metadata.json``, which the training writes, names the base by its hub id;
    peft's own ``base_model_name_or_path`` can be a path on the box it trained on.
    """
    adapter = adapter.resolve()
    for spec in registered:
        if spec.id == model_id:
            return spec.model_copy(update={"local_path": str(adapter)})
    for name, key in (("metadata.json", "base_model"),
                      ("adapter_config.json", "base_model_name_or_path")):
        try:
            base = json.loads((adapter / name).read_text(encoding="utf-8")).get(key)
        except (OSError, ValueError, AttributeError):
            continue
        if base:
            return ModelSpec(id=model_id, engine="vllm", local_path=str(adapter), base_model=base)
    raise SystemExit(f"{model_id} is not registered and {adapter} does not name its base model "
                     "(neither metadata.json nor adapter_config.json)")


def processor_source(base_model: str, adapter: str, adapter_cfg: dict) -> str:
    """Where the tokenizer/processor for the merged model should come from.

    **The base, unless the adapter actually changed the vocabulary.** A LoRA over
    the projection matrices changes no tokens, so whatever the adapter carries is
    a *re-serialization* of the base's processor — written by whichever
    transformers the training ran under, and read later by whichever transformers
    serves it. When those differ, the copy is not merely redundant, it is wrong.

    That is not hypothetical. `dh-unibe/qwen3vl-german-xix-v1` was trained on
    UBELIX and its `tokenizer_config.json` (735 bytes, against the base's 10,868)
    writes `extra_special_tokens` as a **list of strings**. transformers 4.57.6
    calls `.keys()` on that value:

        AttributeError: 'list' object has no attribute 'keys'
            tokenization_utils_base.py:1210 _set_model_specific_special_tokens

    Taking it from the base sidesteps the round-trip entirely — and copying the
    adapter's file instead would only move the failure from merge time to serve
    time, since vLLM loads the tokenizer through the same transformers.

    The exception is an adapter that genuinely added tokens: `modules_to_save`
    covering an embedding, or `trainable_token_indices`. Then the adapter's
    processor is the only correct one and its risks have to be taken.
    """
    if adapter_cfg.get("modules_to_save") or adapter_cfg.get("trainable_token_indices"):
        return adapter
    return base_model


# ── a base that loaded blind ─────────────────────────────────────────────────
#
# 14.10.2026, lightonocr-catmus-caroline in .venvs/vlm-train (transformers 4.57.6):
# the base loaded as Mistral3ForConditionalGeneration, and transformers said
#
#     Some weights of Mistral3ForConditionalGeneration were not initialized from
#     the model checkpoint at lightonai/LightOnOCR-2-1B-base and are newly
#     initialized: ['model.multi_modal_projector.linear_1.weight', …,
#     'model.vision_tower.transformer.layers.23.ffn_norm.weight']
#
# — the whole vision side, random. peft then warned that the adapter's vision
# LoRA had no weights to attach to, the merge ran, every required file landed,
# and the line said DONE. The curated entry is enabled and pinned, so the next
# gateway start would have served a model that cannot see, with a 200 on every
# line. "Complete and blind" is worse than the incomplete directory it replaced,
# which at least failed loudly. So: a base with newly initialised weights is a
# refusal, before anything is written, and the message says which blocks.


class MergeRefused(RuntimeError):
    """The merge must not be written; the message says why, for an operator."""


#: Bases whose checkpoint names the weights differently from the class transformers
#: builds for their ``model_type``, keyed by the ``architectures`` entry of their
#: config. Each value is a ``key_mapping`` for ``from_pretrained`` (regex → name),
#: applied in order, first match wins — and it *replaces* the class's own
#: ``_checkpoint_conversion_mapping`` for the base load, so an entry must cover
#: every rename that base needs. The blind check below is what proves it does.
#:
#: LightOnOCR-2 (#226): its config says ``architectures: [LightOnOCRForConditionalGeneration]``
#: (written by transformers 5.0.0.dev0) but ``model_type: mistral3``, so the Auto class
#: builds a Mistral3 and looks for ``model.vision_tower.*`` / ``model.multi_modal_projector.*``.
#: The checkpoint has the same 218 + 4 tensors as ``model.vision_encoder.*`` /
#: ``model.vision_projection.*`` (read from the safetensors header, 17.10.2026); without
#: this, the whole vision side was initialised at random (#220).
KEY_MAPPINGS: dict[str, dict[str, str]] = {
    "LightOnOCRForConditionalGeneration": {
        r"^model\.vision_encoder\.": "model.vision_tower.",
        r"^model\.vision_projection\.": "model.multi_modal_projector.",
    },
}


def key_mapping_for(base_cfg: dict) -> dict[str, str] | None:
    """The renaming this base needs, from its config's ``architectures``, or None."""
    for arch in base_cfg.get("architectures") or []:
        if arch in KEY_MAPPINGS:
            return dict(KEY_MAPPINGS[arch])
    return None


def adapter_key_mapping(base_mapping: dict[str, str], base_model) -> dict[str, str]:
    """The mapping for the adapter: the base's renames, then the loaded class's own.

    peft applies the class's ``_checkpoint_conversion_mapping`` by itself when no
    mapping is passed; passing one replaces it, so it is appended here. The two do
    not overlap for any entry in :data:`KEY_MAPPINGS` (first match wins in both
    libraries), and peft strips ``base_model.model.`` before matching, so the same
    patterns serve the adapter as the base.
    """
    merged = dict(base_mapping)
    for pattern, replacement in (getattr(base_model, "_checkpoint_conversion_mapping", None)
                                 or {}).items():
        merged.setdefault(pattern, replacement)
    return merged


def loading_failure(missing: list[str], unexpected: list[str]) -> str | None:
    """Why a base whose load left ``missing`` weights must not be merged, or None.

    ``missing`` is what transformers reports as newly initialised; ``unexpected``
    are checkpoint tensors the model had no place for — usually the same weights
    under the names the checkpoint actually uses, which is the whole diagnosis.
    Pure, so the incident is a test.
    """
    if not missing:
        return None
    blocks = sorted({_block(k) for k in missing})
    text = (f"the base loaded blind: {len(missing)} weights were not in its checkpoint "
            f"under the names this transformers expects and were newly initialised "
            f"(blocks: {', '.join(blocks)}; e.g. {', '.join(missing[:2])}). A merge on "
            f"random weights cannot see, so nothing was written.")
    if unexpected:
        text += (f" {len(unexpected)} checkpoint tensors went unused (e.g. "
                 f"{', '.join(unexpected[:2])}) — the same weights under other names, "
                 f"most likely.")
    text += (" If the unused tensors are the same weights under another prefix, add the "
             "renaming to KEY_MAPPINGS in this script (#226); otherwise load the base with a "
             "transformers that knows it natively (another venv), or disable the model in "
             "the registry with a disabled_reason.")
    return text


def _block(key: str) -> str:
    parts = key.split(".")
    if parts and parts[0] == "model" and len(parts) > 1:
        parts = parts[1:]
    return parts[0] if parts else key


def adapter_keys_summary(message: str) -> str:
    """One line for peft's "Found missing adapter keys" warning, with the count.

    The warning carries the whole key list — 192 names for one 24-layer vision
    tower — and scrolls past as a transformers-style UserWarning. The count and
    the first names are what an operator can read; what it means is that the
    adapter's config targets modules the adapter has no weights for, so those
    merge as no-ops (B = 0) and the adapter adapts less than its config says.
    """
    keys: list[str] = []
    start, end = message.find("["), message.rfind("]")
    if 0 <= start < end:
        with contextlib.suppress(ValueError, SyntaxError):
            parsed = ast.literal_eval(message[start:end + 1])
            keys = [str(k) for k in parsed] if isinstance(parsed, list) else []
    if not keys:
        return "peft: " + message.strip()[:300]
    blocks = sorted({_block(k.removeprefix("base_model.model.")) for k in keys})
    return (f"peft found {len(keys)} adapter keys with no weights in the adapter "
            f"(blocks: {', '.join(blocks)}; e.g. {keys[0]}); they merge as no-ops, so the "
            f"adapter adapts less than its config says.")


def merge_one(spec, out_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    adapter = adapter_of(spec)
    print(f"[{spec.id}] base={spec.base_model} adapter={adapter}")
    mapping = key_mapping_for(_base_config_quietly(spec.base_model))
    load_kwargs = {} if mapping is None else {"key_mapping": mapping}
    if mapping:
        print(f"[{spec.id}] renaming checkpoint keys: "
              + ", ".join(f"{k} -> {v}" for k, v in mapping.items()))
    print(f"[{spec.id}] loading base (bf16, CPU) …")
    base, info = AutoModelForImageTextToText.from_pretrained(
        spec.base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        output_loading_info=True, **load_kwargs,
    )
    if (why := loading_failure(list(info.get("missing_keys", [])),
                               list(info.get("unexpected_keys", [])))):
        raise MergeRefused(why)
    print(f"[{spec.id}] applying + merging adapter …")
    peft_kwargs = {} if mapping is None else {"key_mapping": adapter_key_mapping(mapping, base)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        peft_model = PeftModel.from_pretrained(base, adapter, **peft_kwargs)
    for w in caught:
        text = str(w.message)
        if "missing adapter keys" in text:
            print(f"[{spec.id}] WARNING: {adapter_keys_summary(text)}", file=sys.stderr)
        else:
            print(f"[{spec.id}] {w.category.__name__}: {text}", file=sys.stderr)
    merged = peft_model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    if (line := restore_dropped_base_tensors(spec.base_model, out_dir, mapping)):
        print(f"[{spec.id}] {line}")
    # Tokenizer/processor: from the base unless the adapter changed the vocabulary
    # — see processor_source. The previous version took it from the adapter on the
    # assumption that it "carries the chat template + added tokens"; for a LoRA
    # over projection matrices it carries neither, only a re-serialized copy that
    # a different transformers may not be able to read.
    src = processor_source(spec.base_model, adapter, _adapter_config_quietly(adapter))
    print(f"[{spec.id}] processor from {src}")
    AutoProcessor.from_pretrained(src, trust_remote_code=True).save_pretrained(out_dir)
    print(f"[{spec.id}] DONE -> {out_dir}")


# ── what the save left out ───────────────────────────────────────────────────
#
# 06.11.2026, idhefix, gemma4-e4b-german-xix-v1 (training-atr-models#83): the merge
# said DONE, the gateway launched it, and vLLM 0.29 refused the checkpoint —
# "Following weights were not initialized from checkpoint": k_proj, v_proj and
# k_norm of language-model layers 24–41, 54 tensors. Gemma 4 E4B shares the KV
# cache of its last 18 layers with earlier ones; transformers 5 builds those layers
# without their own K/V projections, so it never loads the base's tensors for them
# and save_pretrained never writes them. vLLM builds them anyway and wants them.
#
# Unused by the forward pass is not unused by the loader, so whatever the base's
# checkpoint holds and the save dropped goes back in, from the base, as its own
# shard with an index. The adapter's changes are all in the tensors the save kept:
# a module transformers did not build is one peft had nothing to attach to (the
# E4B adapter has no K/V LoRA on layers 24–41, checked 06.11.2026).

#: The shard the restored base tensors are written to.
RESTORED_SHARD = "model-restored-base.safetensors"
INDEX_NAME = "model.safetensors.index.json"


def dropped_base_tensors(base_keys, saved_keys,
                         mapping: dict[str, str] | None = None) -> dict[str, str]:
    """``{name in the merge: name in the base}`` for what the save left out.

    ``mapping`` is the base load's ``key_mapping`` (regex → replacement, first match
    wins, as transformers applies it): the merge saves the renamed names, so the
    comparison is made after renaming. Pure, so the incident is a test.
    """
    import re

    saved = set(saved_keys)
    out: dict[str, str] = {}
    for key in base_keys:
        target = key
        for pattern, replacement in (mapping or {}).items():
            renamed, n = re.subn(pattern, replacement, key)
            if n:
                target = renamed
                break
        if target not in saved:
            out[target] = key
    return out


def _safetensors_keys(files) -> dict[str, Path]:
    from safetensors import safe_open

    where: dict[str, Path] = {}
    for f in files:
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                where[k] = Path(f)
    return where


def restore_dropped_base_tensors(base_model: str, out_dir: Path,
                                 mapping: dict[str, str] | None = None) -> str | None:
    """Write the base tensors the save dropped into ``out_dir``; one line, or None.

    None when nothing was dropped (or nothing was saved to compare with). The
    restored tensors go to :data:`RESTORED_SHARD`, and the index is written or
    extended so that transformers and vLLM both read the directory as one
    sharded checkpoint.
    """
    import json

    # The restored shard counts as saved, so a second run finds nothing to do.
    saved_files = sorted(out_dir.glob("*.safetensors"))
    if not any(p.name != RESTORED_SHARD for p in saved_files):
        return None
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_dir = Path(snapshot_download(base_model, allow_patterns=["*.safetensors"]))
    base_where = _safetensors_keys(sorted(base_dir.glob("*.safetensors")))
    saved_where = _safetensors_keys(saved_files)
    plan = dropped_base_tensors(base_where, saved_where, mapping)
    if not plan:
        return None

    tensors = {}
    for target, source in plan.items():
        with safe_open(str(base_where[source]), "pt") as h:
            tensors[target] = h.get_tensor(source)
    save_file(tensors, str(out_dir / RESTORED_SHARD), metadata={"format": "pt"})

    index_path = out_dir / INDEX_NAME
    if index_path.is_file():
        index = json.loads(index_path.read_text())
    else:
        index = {"metadata": {}, "weight_map": {k: p.name for k, p in saved_where.items()}}
    index["weight_map"].update({k: RESTORED_SHARD for k in plan})
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")

    return (f"restored {len(plan)} base tensors the save dropped (e.g. "
            f"{', '.join(sorted(plan)[:2])}) -> {RESTORED_SHARD}")


# ── what the merge weighs ────────────────────────────────────────────────────
#
# A VLM adapter is registered without `vram_mb` on purpose (training-atr-models#225):
# what the gateway serves is base plus adapter, merged here, and the adapter alone
# would understate it by the size of the base. So this script is the first place
# the number exists — and until #216 it printed DONE and dropped it, leaving every
# merged VLM on the launcher's 0.70 fallback and `/models` answering null for it.
#
# What is written is a planning number, not the weights (#294). A launch needs the
# weights, an overhead that does not scale with them and the KV cache of one
# request (#130): a 4B Qwen3-VL sized by its weights alone gets 13544 MiB on vLLM
# 0.11 and dies 2.4 GiB short. The weights are read off the disk; the rest comes
# from the models the registry has measured (`planned_vram_mb`). Where nothing
# comparable is measured, the weights are written and the line says they are only
# that; `measure_vram.py --from-journal` settles it after the first launch.

#: The globs that count as weights: the same ones `merged_state` requires.
WEIGHT_GLOBS: tuple[str, ...] = dict(REQUIRED_ARTIFACTS)["weights"]

#: `manager.MIN_HEADROOM`, restated rather than imported: the manager needs httpx,
#: which a training venv that only merges need not have. A test keeps them equal.
MIN_HEADROOM = 1.15


def weights_mib(out_dir: Path) -> int | None:
    """The weight files under ``out_dir`` in MiB, rounded up — or None.

    None when there is nothing to size, because "could not measure" is not
    "needs nothing": a 0 would be read as a declared size, and before #214 it was.
    """
    total = 0
    for glob in WEIGHT_GLOBS:
        for path in out_dir.glob(glob):
            if path.is_file():
                total += path.stat().st_size
    return math.ceil(total / 2**20) if total else None


def planned_vram_mb(spec: ModelSpec, size: int, models: Iterable[ModelSpec],
                    default_venv: str) -> tuple[int, str]:
    """``(vram_mb, how it came about)`` for merged weights of ``size`` MiB.

    Judged by measured models in the venv that will serve ``spec``, because the
    overhead belongs to the vLLM as much as to the model. One on the same
    ``base_model`` is the same network: its weights on the card, overhead and KV
    need are this model's too (the disk says 8465 MiB where the card holds 8797).
    Failing that, the largest overhead measured in the venv is added to the
    weights. Failing that, the weights alone.

    The number is large enough that :data:`MIN_HEADROOM` times it, the least the
    launcher goes ahead with, covers the need.
    """
    venv = spec.vllm_venv or default_venv
    known = [(m.base_model, m.vram_measured) for m in models
             if m.id != spec.id and m.vram_measured is not None
             and m.vram_measured.vllm_venv == venv and m.vram_measured.needed_mib()]
    same = [v for base, v in known if base and base == spec.base_model]
    if same:
        held = max(max(size, v.weights_mib) + v.overhead_mib for v in same)
        kv = max(v.kv_needed_mib or 0 for v in same)
        why = f"as measured on {spec.base_model} in .venvs/{venv}"
    elif known:
        held = size + max(v.overhead_mib for _, v in known)
        kv = 0
        why = (f"weights {size} + the largest overhead measured in .venvs/{venv}; "
               f"{spec.base_model} itself is not measured there")
    else:
        return size, (f"the weights alone: nothing is measured in .venvs/{venv}, and a "
                      "launch needs more than its weights")
    return max(held, math.ceil((held + kv) / MIN_HEADROOM)), why


def record_vram_mb(spec: ModelSpec, out_dir: Path, registry_root: Path | None,
                   models: Iterable[ModelSpec] = (), default_venv: str = "vllm") -> str:
    """Put the number that sizes a launch into ``spec``'s registration; return one line.

    The number is :func:`planned_vram_mb`'s, from ``models``, the registry.

    Writes only to a registration on the share (``<registry_root>/trained/<id>.yaml``):
    that is where the trainer registered the adapter, the file a person edits by
    hand to enable the merged model anyway, and the gateway picks the change up
    at its next look (``RegistryWatch``). A curated entry is a reviewed file and
    gets the line to add instead; so does an entry the gateway does not read.

    Never lowers a value that is there, and never touches a registration that
    carries ``vram_measured``: a number measured on a card beats one sized on
    disk, and ``scripts/measure_vram.py`` owns it. Never raises — the merge has
    succeeded by the time this runs, and a registration that could not be
    written is said, with the line to add by hand, not worn as a failure of the
    merge.
    """
    size = weights_mib(out_dir)
    if size is None:
        return f"weights: nothing to size in {out_dir} — vram_mb left as it is"
    if spec.vram_measured is not None:
        return (f"weights: {size} MiB; registered vram_mb {spec.vram_mb} is measured "
                "(vram_measured) and stays — scripts/measure_vram.py owns it")
    planned, why = planned_vram_mb(spec, size, models, default_venv)
    line = f"vram_mb: {planned}"
    if spec.vram_mb is not None and spec.vram_mb >= planned:
        return f"weights: {size} MiB; registered vram_mb {spec.vram_mb} stays"

    target = None
    if registry_root is not None:
        candidate = Path(registry_root) / TRAINED_DIRNAME / f"{spec.id}.yaml"
        if candidate.is_file():
            target = candidate
    if target is None:
        where = ("config/models.yaml" if spec.hf_repo or spec.zenodo_id
                 else "its registration")
        return (f"weights: {size} MiB — not on the share; add `{line}` to {where} by hand "
                f"({why})")

    try:
        _set_registered_vram_mb(target, planned)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        return (f"weights: {size} MiB — could not write {target} ({type(exc).__name__}: "
                f"{exc}); add `{line}` by hand with the trainer's writer "
                "(docs/INFRASTRUCTURE.md, \"When the gate did not promote a model\")")
    was = "" if spec.vram_mb is None else f" (was {spec.vram_mb})"
    return f"weights: {size} MiB -> {line} written to {target}{was} ({why})"


def _set_registered_vram_mb(target: Path, size: int) -> None:
    """Rewrite one ``trained/<id>.yaml`` with ``vram_mb: size``, atomically.

    The trainer's own convention (training-atr-models ``registration.py``): the
    leading comment lines are kept, the mapping is re-serialised in its order, and
    the result is validated as a ``ModelSpec`` named like the file *before* a
    sibling tmp file replaces the target — the gateway may read it at any moment,
    and `_is_registration` ignores the dotted tmp name while it is being written.
    """
    text = target.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise TypeError(f"expected ONE model as a mapping, got {type(raw).__name__}")
    raw["vram_mb"] = size
    spec = ModelSpec.model_validate(raw)
    if spec.id != target.stem:
        raise ValueError(f"it declares id {spec.id!r}, so it must be named {spec.id}.yaml")
    header = "".join(line for line in text.splitlines(keepends=True)
                     if line.startswith("#"))
    body = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
    unique = f"{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp = target.with_name(f".{target.name}.{unique}.tmp")
    try:
        tmp.write_text(header + body, encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _adapter_config_quietly(adapter: str) -> dict:
    """``_adapter_config`` that answers {} instead of raising.

    An unreadable adapter config must not decide the processor source by crashing
    — {} means "no recorded vocabulary change", which is both the common case and
    the safe one.
    """
    try:
        return _adapter_config(adapter)
    except Exception:  # noqa: BLE001
        return {}


def registered_models(settings) -> Registry:
    """Everything registered, disabled entries included.

    Trained adapters are written `enabled: false` precisely because they are not
    servable until merged — so include_disabled is not a loophole here, it is the
    whole point. The sources are the gateway's, no more (#219): the tracked
    registry, the shared `trained/` (#138) when `ATR_REGISTRY_ROOT` is set, and
    the retired overlay `config/models.local.yaml` only when `ATR_MODELS_OVERLAY`
    names it (#143). Until #219 this script read the overlay unconditionally, as
    the gateway had before #143, and on 14.10.2026 four of its leftover entries —
    ids nothing serves — cost three base loads and one 17 GB download before
    failing on adapters that are not there. Precedence is the gateway's.
    """
    reg = load_registry(settings.models_config)
    local = [] if settings.models_overlay is None else load_overlay(settings.models_overlay)
    shared = []
    if settings.registry_root is not None:
        shared = read_trained(settings.registry_root)
        if shared is None:
            # Said here and not left to the listing: otherwise `--only <our model>`
            # answers "no matching vLLM LoRA model", which blames the id.
            print(f"cannot read {Path(settings.registry_root) / TRAINED_DIRNAME} — models "
                  "registered on the share are missing from this run. Is it mounted?",
                  file=sys.stderr)
            shared = []
    return combine(reg, local, shared, include_disabled=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="merge only this model id")
    ap.add_argument("--adapter", type=Path,
                    help="with --only: merge the adapter in this directory, whatever the "
                         "registry names for the model, or whether it knows it")
    ap.add_argument("--list", action="store_true", help="list vLLM LoRA models and exit")
    ap.add_argument("--force", action="store_true", help="re-merge even if the output exists")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="merge even when the preflight says this venv cannot")
    args = ap.parse_args()
    if args.adapter and not args.only:
        ap.error("--adapter needs --only: one adapter is one model")

    settings = get_settings()
    registry = registered_models(settings)
    lora_specs = [s for s in registry.by_engine("vllm") if s.base_model]

    if args.list:
        for s in lora_specs:
            print(f"{s.id:40s} base={s.base_model}  adapter={adapter_of(s)}")
        return 0

    root = Path(settings.vllm_merged_dir)
    todo = [s for s in lora_specs if not args.only or s.id == args.only]
    if args.adapter:
        todo = [spec_for_adapter(args.only, args.adapter, lora_specs)]
    if not todo:
        print(f"no matching vLLM LoRA model (have: {[s.id for s in lora_specs]})", file=sys.stderr)
        return 2

    def recorded(spec: ModelSpec, out: Path) -> str:
        return record_vram_mb(spec, out, settings.registry_root, registry.all(),
                              settings.vllm_python.parent.parent.name)

    failed = []
    for spec in todo:
        out = root / spec.id
        exists, missing = merged_state(out)
        if exists and not missing and not args.force:
            print(f"[{spec.id}] already merged at {out} (use --force to redo)")
            # A model merged before #216 never had its size recorded; the skip is
            # the only time this script sees it again.
            print(f"[{spec.id}] {recorded(spec, out)}")
            continue
        if exists and missing:
            # Re-merge rather than skip: a half-written directory is the one case
            # where "already merged" was actively harmful, because the thing it
            # skipped is the thing that would have fixed it.
            print(f"[{spec.id}] {out} is INCOMPLETE (no {', '.join(missing)}) — re-merging",
                  file=sys.stderr)

        # Before the base load, not after it: every fatal blocker here is a
        # failure that would otherwise arrive ten minutes and several GB later,
        # wearing an error message that points at the wrong thing.
        blockers = [] if args.skip_preflight else preflight(spec)
        for b in blockers:
            print(f"[{spec.id}] {b}", file=sys.stderr)
        if any(b.fatal for b in blockers):
            # Not an exception: one unmergeable model must not cost the others in
            # the same run, which is exactly what a bare `--only`-less invocation
            # is for.
            print(f"[{spec.id}] skipped (--skip-preflight overrides)", file=sys.stderr)
            failed.append(spec.id)
            continue

        try:
            merge_one(spec, out)
        except MergeRefused as exc:
            print(f"[{spec.id}] FAILED: {exc}", file=sys.stderr)
            failed.append(spec.id)
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"[{spec.id}] FAILED: {exc!r}", file=sys.stderr)
            failed.append(spec.id)
            continue
        print(f"[{spec.id}] {recorded(spec, out)}")

    if failed:
        print(f"\n{len(failed)} failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"\nMerged models are in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
