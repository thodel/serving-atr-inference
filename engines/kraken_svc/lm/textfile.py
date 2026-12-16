"""The file a decoder language model is made from (#309).

gzip of one JSON header line and the training lines as little-endian int16
classes of the recogniser: every line followed by 0, one 0 in front. The n-gram
is counted from it when the engine loads it, which takes seconds, and the file
stays a few megabytes instead of some hundred.

The header carries the recogniser's classes (``classes[i]`` is the character
kraken writes for class *i*, class 0 is the blank). Class numbers mean nothing
without them: the same number is another character in another model, and a file
used with the wrong one would give confident nonsense. So the engine compares
them with the loaded model and refuses a file that does not fit.

**The file holds the training text.** Whoever may not read the transcriptions
may not have this file either.

Standard library only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import unicodedata
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

FORMAT = "atr-decoder-lm/1"


@dataclass(frozen=True)
class LmText:
    classes: list[str]
    tokens: array            # array("h")
    about: dict              # free text: what the lines are, who made the file


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def encode(lines: Iterable[str], classes: Sequence[str]) -> tuple[array, dict[str, int]]:
    """Lines as classes, and the characters the model does not have (left out)."""
    number = {c: i for i, c in enumerate(classes) if i}
    tokens, missing = array("h", [0]), {}
    for line in lines:
        text = unicodedata.normalize("NFD", line.strip())
        if not text:
            continue
        for c in text:
            if c in number:
                tokens.append(number[c])
            else:
                missing[c] = missing.get(c, 0) + 1
        tokens.append(0)
    return tokens, missing


def write(path: str | Path, classes: Sequence[str], tokens: array, about: dict | None = None) -> str:
    """Write the file; returns its sha256. The same input gives the same bytes."""
    body = array("h", tokens)
    if sys.byteorder == "big":
        body.byteswap()
    head = json.dumps({"format": FORMAT, "classes": list(classes), "tokens": len(tokens),
                       "about": about or {}}, ensure_ascii=False, sort_keys=True)
    with Path(path).open("wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0) as f:
        f.write(head.encode("utf-8") + b"\n" + body.tobytes())
    return sha256_of(path)


def read(path: str | Path) -> LmText:
    with gzip.open(path, "rb") as f:
        try:
            head = json.loads(f.readline())
        except ValueError as exc:
            raise ValueError(f"{path} is not a decoder language model: no JSON header") from exc
        if not isinstance(head, dict) or head.get("format") != FORMAT:
            raise ValueError(f"{path} is not a decoder language model ({FORMAT})")
        tokens = array("h")
        tokens.frombytes(f.read())
    if sys.byteorder == "big":
        tokens.byteswap()
    if len(tokens) != head["tokens"]:
        raise ValueError(f"{path} is incomplete: {len(tokens)} of {head['tokens']} characters")
    return LmText(classes=head["classes"], tokens=tokens, about=head.get("about") or {})
