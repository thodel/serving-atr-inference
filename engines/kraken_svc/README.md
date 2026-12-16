# Kraken Engine Service

Standalone FastAPI service wrapping [kraken](https://github.com/mittagessen/kraken)
for ATR/OCR and layout analysis.

## What it does

- **`POST /segment`** – layout analysis via kraken's `blla` segmenter. Returns line bounding boxes and baselines.
- **`POST /recognize`** – OCR/HTR using a kraken recognition model. The `model`
  form field is either a **Zenodo DOI** (downloaded and cached on first use) or a
  **local path** — a weights file, or a directory the trainer registered under
  `~/atr-cache/trained/<model_id>/`. Models this box trained have no DOI, and this
  service has no registry to look one up in, so the gateway sends their
  `local_path` (#36).
- **`POST /ocr`** – legacy alias for `/recognize`, compatible with `agentic_historian`'s `KrakenHTTPClient`.

The service is **lazy**: no model is loaded at startup. Downloaded models are
cached in `engines/kraken_svc/models_cache/`; local ones are read where they are.

Weights are loaded through `atr_serving.kraken_loader`, which prefers
`kraken.models.load_models` — it dispatches on the file and therefore reads
**safetensors as well as CoreML**. The old `kraken.lib.models.load_any` is
CoreML-only in kraken 7.0.2 while `ketos train` writes safetensors by default,
which is why this service could not serve the trainer's own output and why
`atr-party` could not load its model at all (**#32**).

## Installing

Use the shared `scripts/make_venvs.sh` script:

```bash
cd ~/Repo/serving-atr-inference
bash scripts/make_venvs.sh kraken
```

This creates `.venvs/kraken` with all dependencies from `requirements.txt`
(including kraken, torch, torchvision). Pass the target explicitly: several
requirement files are ranges, so a bare run silently upgrades a serving engine
under a running service.

## Running

Development:

```bash
.venvs/kraken/bin/python -m uvicorn kraken_svc.app:app --host 127.0.0.1 --port 8201 --reload
```

Or directly:

```bash
.venvs/kraken/bin/python -m kraken_svc.app
```

Production (systemd) — idhefix has **no passwordless sudo**, so these are
`systemctl --user` units, installed by `scripts/install_user_units.sh`:

```bash
bash scripts/install_user_units.sh
systemctl --user enable --now atr-kraken
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | `{"status": "ok", "model_loaded": bool, "model_id": str|null}` |
| `GET` | `/models` | `{"models": [str, …]}` — IDs cached on disk |
| `POST` | `/segment` | multipart image → `SegmentResponse` |
| `POST` | `/recognize` | multipart image + `model` param → `RecognitionResult` |
| `POST` | `/ocr` | same as `/recognize` (legacy alias) |

## Reading with a language model (`decoder=lm`)

A kraken model can be read with a character language model in its decoder (#309).
It is **off unless a request asks for it**:

```bash
curl -H "X-API-Key: $ATR_API_KEY" -F image=@page.jpg \
  -F model=kraken-medieval-finetune-vs-scratch-02-r1-04da08b11c69 -F decoder=lm \
  http://localhost:8200/recognize
```

Without the field the engine decodes with kraken's own decoder, and the answer is the
one it always was. With it, the answer carries `decoder_lm`: the checksum of the language
model and the settings it was read with. A model without a registered language model is a
422, and one whose file is missing or changed is an engine error; neither falls back to
an ordinary reading. `GET /models` shows which models have one.

### What it does

The decoder looks for the text with the highest
`log P(image) + alpha · log P(text) + beta · length`, where `P(text)` is a character
n-gram over the model's own training transcriptions. Cuts and confidences come from the
image alone, by aligning the finished text to it.

### What to know before using it

For `kraken-medieval-finetune-vs-scratch-02-r1-04da08b11c69`, character error rate on
given lines, against the ground truth:

| | without | with |
|---|---|---|
| german-medieval-v1, test part (694 pages) | 0.198 | 0.151 |
| – German (149 documents) | 0.189 | 0.150 |
| – French (36 documents) | 0.187 | 0.129 |
| – Latin (15 documents) | 0.240 | 0.182 |
| St. Gallen missives, against the edition (250 letters) | 0.144 | 0.113 |

It costs about 30 ms of CPU per line, so 0.7 s for a page of 24 lines, during which the
engine reads nothing else. The first reading after a start also loads the language model:
about 4 s and 0.5 GB of RAM, no VRAM.

- **It also spoils words.** On the test part, 6.6 % of the words the plain reading had
  right were wrong afterwards, against 6.5 times as many put right. Where the hand is
  unclear it writes what is usual in its text. For work on spelling, or where every
  letter has to be the scribe's, read without it.
- **`confidence` is not comparable** between the two readings. It stays the recogniser's
  own probability, so a letter written against the image has a low value, and the mean
  falls (0.80 to 0.74 on the test part) although the text is better.
- It is made for **one recogniser**: its alphabet, its text, its weights. The engine
  refuses a file made for another model.
- The gain was measured on hands of the 14th to 17th centuries that resemble the training
  text. For anything else, measure first.

### Giving a model a language model

1. `scripts/make_decoder_lm.py` turns the model's training lines into the file. Leave out
   everything you validate or test on. **The file contains those lines**: put it where
   they may be read.
2. Set `alpha`, `beta`, `beam` and the order on validation pages. Two files can be mixed
   (`weight`), for instance the training lines and edited sources.
3. Add `decoder_lm` to the model in `config/models.yaml`, with the sha256.

The decoder is C++ (`lm/ctc_lm.cpp`), compiled by `scripts/build_kraken_decoder.sh`;
`make_venvs.sh kraken` runs that too. After a change to the source: build, then restart
`atr-kraken`.

## Compatibility

`POST /ocr` is provided for backward compatibility with
`agentic_historian`'s `KrakenHTTPClient`, which calls `/ocr` instead of `/recognize`.

## Ports

- **8201** – kraken engine (configured in `src/atr_serving/config.py`)