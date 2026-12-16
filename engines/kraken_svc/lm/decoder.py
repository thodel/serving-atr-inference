"""kraken's decoder, with a character language model (#309).

``TorchSeqRecognizer.decoder`` is a plain attribute: a function from the network's
class probabilities to ``(class, start, end, confidence)`` per character.
:class:`LmDecoder` is such a function. kraken itself stays as it is, and a reading
without a language model never comes near this module.

The search is C++ (``ctc_lm.cpp``), built by ``scripts/build_kraken_decoder.sh``;
in Python a page would take minutes. The library carries the hash of the source
it was built from, so a ``git pull`` without a rebuild is an error that says so
and not a decoder that differs from the code next to it.

**Confidence** is the recogniser's alone: the highest probability the network gave
the character on the frames it is aligned to, as kraken's own decoder computes
it. The language model is not in it. A character the model put there against the
image therefore has a *low* confidence, which is what a reader needs to know, but
it also means that a page read with the model has a lower mean than the same page
without, while its text is better. Do not compare the two.
"""

from __future__ import annotations

import ctypes
import hashlib
import threading
from array import array
from collections import OrderedDict
from pathlib import Path

from atr_serving.contracts import DecoderLm

from . import textfile

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "ctc_lm.cpp"
LIBRARY = HERE / "libctc_lm.so"
BUILD = "scripts/build_kraken_decoder.sh"

#: Language models kept in memory. Each takes some hundred MB of RAM (no VRAM);
#: two, because a reading may mix two.
KEEP = 2


class DecoderLmError(RuntimeError):
    """The language model asked for cannot be used; the message says why."""


_library: ctypes.CDLL | None = None
_lock = threading.Lock()
_models: OrderedDict[tuple[str, int], "CharLm"] = OrderedDict()


def source_hash() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]


def _load_library() -> ctypes.CDLL:
    global _library
    if _library is not None:
        return _library
    if not LIBRARY.is_file():
        raise DecoderLmError(f"the decoder is not built on this host: run {BUILD}")
    try:
        lib = ctypes.CDLL(str(LIBRARY))
    except OSError as exc:
        raise DecoderLmError(f"the decoder cannot be loaded ({exc}): run {BUILD}") from exc
    lib.atr_source_hash.restype = ctypes.c_char_p
    built = lib.atr_source_hash().decode()
    if built != source_hash():
        raise DecoderLmError(
            f"the decoder was built from other source (built {built}, here {source_hash()}): "
            f"run {BUILD} and restart the engine")
    p = ctypes.c_void_p
    lib.atr_lm_build.restype, lib.atr_lm_build.argtypes = p, [p, ctypes.c_int64, ctypes.c_int, ctypes.c_int]
    lib.atr_lm_free.restype, lib.atr_lm_free.argtypes = None, [p]
    lib.atr_lm_bytes.restype, lib.atr_lm_bytes.argtypes = ctypes.c_int64, [p]
    lib.atr_lm_log_prob.restype = ctypes.c_double
    lib.atr_lm_log_prob.argtypes = [p, p, ctypes.c_int, ctypes.c_int]
    lib.atr_decode.restype = ctypes.c_int
    lib.atr_decode.argtypes = [p, ctypes.c_int, ctypes.c_int, ctypes.c_int, p, p, ctypes.c_double,
                               ctypes.c_double, ctypes.c_double, ctypes.c_int, p, p, p, p]
    _library = lib
    return lib


class CharLm:
    """One character n-gram in memory."""

    def __init__(self, text: textfile.LmText, order: int) -> None:
        self._lib = _load_library()
        self.classes, self.order = text.classes, order
        address, n = text.tokens.buffer_info()
        self.handle = self._lib.atr_lm_build(address, n, order, len(text.classes))
        if not self.handle:
            raise DecoderLmError(
                f"no {order}-gram could be built: {n} characters over {len(text.classes)} classes")

    def __del__(self) -> None:
        if getattr(self, "handle", None):
            self._lib.atr_lm_free(self.handle)
            self.handle = None

    @property
    def bytes(self) -> int:
        return self._lib.atr_lm_bytes(self.handle)

    def log_prob(self, context: list[int], c: int) -> float:
        """log P(c | context); the context starts with 0, the line's beginning."""
        ctx = array("h", context)
        return self._lib.atr_lm_log_prob(self.handle, ctx.buffer_info()[0], len(ctx), c)


def _char_lm(path: str, sha256: str, order: int) -> CharLm:
    with _lock:
        found = _models.get((sha256, order))
        if found is not None:
            _models.move_to_end((sha256, order))
            return found
        if not Path(path).is_file():
            raise DecoderLmError(f"language model {path} does not exist on this host")
        measured = textfile.sha256_of(path)
        if measured != sha256:
            raise DecoderLmError(
                f"language model {path} is not the registered one: sha256 {measured[:12]}…, "
                f"registered {sha256[:12]}…")
        try:
            text = textfile.read(path)
        except (OSError, ValueError, KeyError, EOFError) as exc:
            raise DecoderLmError(f"language model {path} cannot be read: {exc}") from exc
        lm = CharLm(text, order)
        _models[sha256, order] = lm
        while len(_models) > KEEP:
            _models.popitem(last=False)
        return lm


def classes_of(codec) -> list[str]:
    """kraken's classes as a list: position = class, "" for the blank."""
    out = {0: ""}
    for char, labels in codec.c2l.items():
        labels = [int(x) for x in labels]
        if len(labels) != 1:
            raise DecoderLmError(
                f"the recogniser writes {char!r} as {len(labels)} classes; the decoder "
                "handles one class per character only")
        out[labels[0]] = char
    if sorted(out) != list(range(len(out))):
        raise DecoderLmError("the recogniser's classes have gaps")
    return [out[i] for i in range(len(out))]


class LmDecoder:
    """A drop-in for ``kraken.lib.ctc_decoder.greedy_decoder``."""

    def __init__(self, config: DecoderLm, codec) -> None:
        self.config = config
        self._lib = _load_library()
        self._lms = [_char_lm(s.path, s.sha256, s.order) for s in config.sources]
        classes = classes_of(codec)
        for source, lm in zip(config.sources, self._lms, strict=True):
            if lm.classes != classes:
                raise DecoderLmError(
                    f"language model {source.path} was made for another recogniser: "
                    f"{len(lm.classes)} classes there, {len(classes)} here, or other characters")

    def __call__(self, outputs, seq_lens=None) -> list[list[tuple[int, int, int, float]]]:
        """``outputs``: (C, W) or (N, C, W) float32 probabilities, as kraken hands them over."""
        view = memoryview(outputs)
        if view.format != "f" or not view.c_contiguous or view.ndim not in (2, 3):
            raise TypeError(f"expected contiguous float32 (N, C, W), got {view.format!r} {view.shape}")
        n, classes, width = view.shape if view.ndim == 3 else (1, *view.shape)
        lengths = [width] * n if seq_lens is None else [int(x) for x in seq_lens]
        if seq_lens is None and n != 1:
            raise ValueError("seq_lens need to be set for batch decoding.")
        # the address of the first value, without a copy
        address = _address(outputs, view)
        return [self._line(address + i * classes * width * 4, classes, width, min(lengths[i], width))
                for i in range(n)]

    def _line(self, address: int, classes: int, width: int, length: int) -> list[tuple[int, int, int, float]]:
        size = max(length, 1)
        label, start, end = ((ctypes.c_int32 * size)() for _ in range(3))
        conf = (ctypes.c_float * size)()
        c, second = self.config, self._lms[1].handle if len(self._lms) > 1 else None
        got = self._lib.atr_decode(address, classes, width, length, self._lms[0].handle, second,
                                   c.sources[0].weight, c.alpha, c.beta, c.beam, label, start, end, conf)
        if got < 0:
            raise RuntimeError(f"the decoder failed on a line of {length} steps and {classes} classes ({got})")
        return [(label[i], start[i], end[i], conf[i]) for i in range(got)]


def _address(outputs, view: memoryview) -> int:
    data = getattr(outputs, "ctypes", None)          # numpy
    if data is not None:
        return int(data.data)
    return ctypes.addressof(ctypes.c_char.from_buffer(view))
