#!/usr/bin/env python3
"""Make the language-model file for a kraken recogniser (#309).

Run it in the kraken venv, with the transcriptions the recogniser was trained on:
one manuscript line per line of text, as the ground truth writes them. Leave out
every page you validate or test on, and text that repeats them.

    PYTHONPATH=src:engines .venvs/kraken/bin/python scripts/make_decoder_lm.py \
        --model weights.mlmodel --lines lines.txt --out decoder.lm --about "what the lines are"

It prints the sha256 for ``decoder_lm`` in the registry. The weights (alpha, beta,
beam) come from validation pages, not from here. The file contains the lines
themselves: their licence is the file's.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from atr_serving.kraken_loader import load_recognition_model
from kraken_svc.lm import textfile
from kraken_svc.lm.decoder import classes_of


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the recogniser's .mlmodel")
    ap.add_argument("--lines", required=True, type=Path, help="UTF-8 text, one line per manuscript line")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--about", default="", help="what the lines are, kept in the file")
    a = ap.parse_args()
    classes = classes_of(load_recognition_model(a.model).codec)
    # split on "\n" only: splitlines() would also cut at characters that occur in text
    tokens, missing = textfile.encode(a.lines.read_text(encoding="utf-8").split("\n"), classes)
    sha = textfile.write(a.out, classes, tokens, {"model": Path(a.model).name, "lines": a.about})
    if missing:
        top = sorted(missing.items(), key=lambda x: -x[1])[:20]
        print(f"left out, not in the recogniser's alphabet: {sum(missing.values())} characters, {top}")
    print(f"{a.out}: {len(tokens)} classes of {len(classes)}\nsha256: {sha}")


if __name__ == "__main__":
    main()
