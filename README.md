# serving-atr-inference

Flexible ATR/OCR/HTR inference server. It runs many heterogeneous recognition models
(vLLM VLMs, TrOCR, kraken, party) side by side on **idhefix**, a 2× A40 box, and serves
them behind one HTTP API. Clients (e.g. `agentic_historian`) call in over the network
and never run models locally.

Since 16.09.2026, training runs on a second machine, **asteraix**, from its own
repository, [training-atr-models](https://github.com/thodel/training-atr-models). This
gateway still fronts it at `/train/*`, and the models it trains reach `/models` through
a registry on the shared research share. Which machine does what, which service runs
where, and which values must agree across the two machines is described in
**[`docs/INFRASTRUCTURE.md`](docs/INFRASTRUCTURE.md)**.

See [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) for the gateway's design. Work is
tracked as independently-codeable [GitHub issues](../../issues).

## Architecture (one line)

A dependency-free **FastAPI gateway** routes to **isolated per-engine services**
(kraken, trocr and party as systemd units; vLLM as children of the gateway), each in
its own venv, because the engine families need mutually incompatible
`torch`/`transformers` pins. `/train/*` is a thin proxy to the trainer on asteraix.

## How it was conceived

**The client contract came first.** Before this repository existed,
`agentic_historian` already spoke to a small kraken service through
`agent_a/kraken_client.py` — `/health`, `/models`, `/segment`, `/recognize`,
`/ocr`, an `X-API-Key` header. The gateway was built to *satisfy that contract*
rather than to replace it, which is why a client gained four engine families
without changing a line.

**One API over families that cannot share a process.** A vLLM wheel, kraken 7,
a `VisionEncoderDecoderModel` and party pin mutually incompatible
`torch`/`transformers` versions; `os-vlm-tester` spent its life discovering that.
So each engine gets its own venv and its own service, and the gateway itself has
**no ML dependencies at all** — it can be restarted, tested and reasoned about
without a GPU, and an engine can be upgraded without touching the others.

**Selection belongs to the caller.** The gateway knows which models it can run,
not which model a 15th-century Kurrent page deserves. `config/models.yaml` is the
single source of truth for the former, published at `GET /models` with scripts,
languages, centuries and level; `agentic_historian`'s `model_selector.py` decides
the latter against that live registry. A new model is a registry entry here, and
nothing at all on the client side.

**Residency is a scheduling problem, not a configuration.** Two A40s hold a small
number of large VLMs, so models are lazy and evictable and the budget is
inspectable (`GET /gpu`). It is also why a batch caller iterates model-major:
page-major pays an evict-and-reload per page.

**Fail loudly — a `200` must mean something.** `/ocr` never answers
`200 {"text": ""}` because a model could not be loaded; an empty text with
`lines: 0` means the page had no detected lines. An unknown id is a `404` that
lists the known ones, a model that does not fit its card is a `503` naming free
and needed MB, and an unreachable trainer is a `502` naming the URL — never a job
id for a job that was never created. Three of seven engines once returned 500s in
production while the registry claimed all seven (#21, #30, #32); every rule in
this paragraph is a consequence.

**Registered is not servable.** A trained model is registered `enabled: false`
and advertised only after a real page has gone through the real engine — the
promotion gate below. The same instinct applies to results: a job with no
readable CER is failed, not completed.

**Training was here, and then it was not.** Serving and training shared one box
and one card until 16.09.2026, where a QLoRA run holding ~30 GB left vLLM 0.59 GB
and killed it — which blocked *every* gateway VLM for the duration. Training now
lives on its own machine in its own repository, and the only thing that crosses is
HTTP.

## Who calls this gateway

```mermaid
flowchart LR
  subgraph tei["tei.dh.unibe.ch"]
    bot["agentic_historian<br/>bot · batch runner"]
    mcp["ATR-MCP<br/>/mcp/atr"]
  end
  subgraph idhefix["idhefix · 130.92.59.240 · 2× A40"]
    gw["gateway :8200<br/>no ML deps"]
    eng["kraken :8201 · trocr :8202<br/>party :8203 · vLLM :8210+"]
  end
  subgraph asteraix["asteraix · 130.92.59.242 · 2× A40"]
    tr["atr-train :8204<br/>training-atr-models"]
  end
  share[("research share<br/>models.yaml · registry/trained · hf_hub")]
  hf["🤗 dh-unibe"]

  bot -->|"ATR_API_KEY · /models /ocr /recognize /segment"| gw
  bot -->|"/train/* · read-only today"| gw
  mcp -->|"ATR_API_KEY"| gw
  gw --> eng
  gw -->|"ATR_TRAIN_API_KEY · proxy"| tr
  tr -->|"promotion gate · POST /ocr"| gw
  gw -->|"publishes models.yaml"| share
  tr -->|"registry/trained/ID.yaml · weights"| share
  share -->|"trained registrations, no restart"| gw
  hf --> eng
  tr --> hf
```

| edge | who initiates | key | what it is |
|---|---|---|---|
| tei → `:8200` | `agentic_historian`, ATR-MCP | `ATR_API_KEY` | recognition, the live registry, `GET /gpu` |
| tei → `:8200/train/*` | `agentic_historian` | `ATR_API_KEY` | job records, stage logs, `GET /train/gpu` — read-only from the bot today |
| `:8200` → asteraix `:8204` | this gateway | `ATR_TRAIN_API_KEY` | the `/train/*` proxy; the trainer's allowlist admits idhefix and its own loopback |
| asteraix → `:8200/ocr` | the trainer | `ATR_API_KEY` | the promotion gate: does the new model actually transcribe? |
| share ↔ both | neither — a mounted filesystem | — | the curated registry out, trained registrations and weights in; the weights cross no network |

Two consequences worth stating once. **The trainer is not reachable from tei**,
by design: there is one door on `:8200` and one key per direction, so a leaked
key opens one direction only. And **a model trained on Monday is routable on
Tuesday without a deployment**: the trainer writes `registry/trained/ID.yaml` to
the share, this gateway reads it (#138), and the caller's next `GET /models`
shows it — provided the promotion gate passed.

## Status

Serving runs on idhefix as `systemctl --user` units (`deploy/systemd/`). Training runs
on asteraix; this repository's in-repo trainer is retired
([`docs/INFRASTRUCTURE.md` § Services](docs/INFRASTRUCTURE.md#services)).

| part | state |
|---|---|
| gateway `:8200`: curated registry (`config/models.yaml`), `/health`, `/models`, recognition routing | done |
| engine services: kraken, TrOCR, party, vLLM (`engines/`) | done; #30 (3 of 7 engines returning 500 in production) and #32 (party could not load its safetensors) are closed |
| `GET /gpu` for idhefix's cards and the vLLM budget; `GET /train/gpu` for asteraix's | done (#139) |
| serving what was trained | in code: `local_path` specs and a promotion gate that advertises only what has actually transcribed a page (#36); since #138 the trained registrations are read from the shared registry and served without a restart |
| `/train/*` proxy to the trainer on asteraix | done (#137): timeouts, a separate key, errors that name the trainer |
| training: the kraken, VLM (QLoRA on Qwen3-VL) and TrOCR backends, per-epoch curves, hub publishing | built here until 16.09.2026, now developed in [training-atr-models](https://github.com/thodel/training-atr-models); the in-repo copy is retired, and its removal is a follow-up of #143 |
| **are any of the numbers meaningful?** | answered (#52): the eval material is sound, and the first bad rows were a training-design problem (below) |

The results below were measured on idhefix, before the split. They stay attributed to
the machine they were measured on ([`docs/SPLIT_PLAN.md`](docs/SPLIT_PLAN.md), T0.4).

First full VLM run (2026-08-08, Thun demo pair, `max_pages: 40`, 1 epoch): 52 pages →
783 line crops, 38 steps in 5 min, **CER 0.466** against **1.837** for the un-adapted
base. Most of that gap is the model learning to stop at the line rather than learning to
read — see [`docs/VLM_TRAINING.md`](docs/VLM_TRAINING.md), which states the caveat
alongside the number.

### Training results — one variable at a time

Every kraken run below uses the **same** 1,898 training lines and the **same** held-out
Thun eval projects. Each row changes exactly one thing from the row above, so the
deltas mean something. Full measurements in
[`docs/TRAINING_PLAN.md`](docs/TRAINING_PLAN.md) §9–9c.

| model | what changed | CER | ins | del | sub |
|---|---|---:|---:|---:|---:|
| `thun-missiven-v1` | from scratch, `batch_size: 256`, 50 ep | 0.9838 | 11,191 | 2 | 186 |
| `thun-finetune-v1` | + Textura base, `batch_size: 16`, 30 ep | 0.3921 | 1,437 | 546 | 2,552 |
| `thun-kurrent-v1` | Textura → **Kurrent** base | **0.2350** | 470 | 796 | 1,452 |
| `thun-kurrent-v2` | 30 → 90 epochs (10,710 steps) | **0.2180** | 395 | 814 | 1,312 |

Two other runs sit outside the chain: `kraken-medieval-scripts-v1` (CER 0.7074, mixed
Leuven corpora scored on Bernese material) and `qwen3vl-thun-smoke` (the VLM backend's
first real run, CER 0.466 against 1.837 for the un-adapted base — see
[`docs/VLM_TRAINING.md`](docs/VLM_TRAINING.md)).

**The VLM backend, scored on the same eval set** (§9e). `qwen3vl-german-medieval-v1`
trained a Qwen3-VL-8B QLoRA on 4,124 lines of mixed German and reached **CER 0.2324**
— more than twice the data of `thun-kurrent-v2` and 6 % behind it. The profile differs
more than the total: 41 % fewer *omissions* (232 vs 395), 6 % more *added* text (866 vs
814, `length_ratio` 1.055) and 20 % more substitutions (1,575 vs 1,312). The VLM reads
more of each line and gets more of it wrong — a language model produces plausible German
where a CTC network maps visual evidence, and four thousand lines do not anchor that in
the hands.

**Breadth reaches what specialisation reached** (§9f). A model trained on 325,454
lines from Zurich, Bullinger, Königsfelden and Basel — and which **never saw a page
of Thun** — scores **CER 0.2138** on the Thun eval set, against 0.2180 for a model
fine-tuned on Thun itself. Same `val.arrow`, same 11,566 characters, so the two are
exactly comparable. 171× the data for 1.9 % is not the story; *transfer* is: four
unrelated archives now buy what in-domain fine-tuning used to require.

**Breadth plus specialisation beats either** (§9g). `corpus-thun-ft-v1` — the
corpus model fine-tuned on Thun's own 1,898 lines — reaches **CER 0.2054** on the
same 11,566 characters, against 0.2138 for the corpus model alone and 0.2180 for
the Thun-only fine-tune.

**Where the lever is now.** §9c spent the base, §9d spent the epochs, §9e spent the
engine. What remains is the corpus — and that turned out to be a *selection* problem:
the dataset every run above drew from is
[Flemish](https://huggingface.co/datasets/dh-unibe/image-text_medieval-scripts_xiv-xv-xvi)
(548,322 pages of Leuven registers), and its German content came to 291 usable pages,
while 9,885 pages of Zurich council books sat in a dataset nobody had queried.
`scripts/plan_corpus.py` (#87) scores the 32 dh-unibe datasets on period, language and
script class, removes projects that two datasets both publish — there are several — and
plans a **23,161-page** German corpus of the 14th–16th century (~219,000 lines,
against 4,124 for the hand-picked selection). See
[`docs/TRAINING_PLAN.md`](docs/TRAINING_PLAN.md) §11 and
[`docs/TRAINING.md`](docs/TRAINING.md) §8c.

Compiling that corpus takes ~2½ hours and ~41 GB of arrow, and between 24 August and
5 September it was compiled **eight times** — five of those differing from the run
before only in a hyperparameter the *train* stage reads. A job's compiled corpus is
now keyed on what was selected (repo, revision, projects, split, partition, seed,
granularity — never the training parameters) and reused, so those five are one
compile. Only kraken: a ketos `.arrow` embeds its line images and can be read from
anywhere, while the VLM's JSONL samples name paths inside the job directory. An
artefact built from an unpinned `revision` expires after 7 days, because serving last
month's pages while reporting a fresh compile would be worse than the waste it
replaces (#109, [`docs/TRAINING.md`](docs/TRAINING.md) §8b-bis).

**What the first row was.** Every early model, CTC and autoregressive alike, emitted
*more* characters than the reference contains. Two explanations were possible (#52):
bad eval material, or a training-design problem. It was the second:

> from scratch on 1,898 lines at `batch_size: 256` is 8 batches per epoch, so **400
> optimizer steps** over 50 epochs for a 15.2 M-parameter network from random weights —
> with `1cycle` ramping and annealing the learning rate across all 400.

In this project `insertions` are characters **missing** from the hypothesis, not extra
ones (inverted from standard ASR usage; pinned by `tests/test_edit_convention.py`), so
11,191 insertions against 2 deletions and 186 substitutions means the output was very
nearly **empty** — CTC blank collapse. An under-trained network cannot yet discriminate
characters, and the fastest loss reduction available is to put all its mass on the blank
label. The defaults are right for
the ~18 M-line corpus they were written against and wrong by three orders of magnitude
here. **The step-count guard (#72) now refuses such a configuration** between prepare
and compile, before any GPU time, with the arithmetic in the error.

**The eval material was audited and is sound** — `scripts/audit_eval_material.py`
reports a median 12.15 px of line per reference character over 189 lines, 98.4 % inside
the plausible band. No GPU, no model: it reads the PageXML prepare already wrote. Run it
on any job before believing its CER.

**Two findings worth carrying to the next corpus.**

*The error shape says more than the CER.* Insertions collapsing 11,191 → 470 while
substitutions fall 2,552 → 1,452 is a model that went from emitting characters without
aligning to the text, to reading it and getting characters wrong. By the third run
deletions exceed insertions — under-trained but calibrated, which is what argues for
more epochs rather than another base.

*Match the hand before the century.* Kurrent is a century **later** than the Thuner
Missiven and still beat a Textura base of the right period by 40 % relative. A CTC
network transfers letterforms, and a formal book hand shares few with chancery cursive
however close the dates.

**Epochs are spent** (§9d): tripling them bought 7 % relative, at a per-epoch rate 4.7×
lower than the stretch before. Each lever bought less than the one before — 0.59 CER from
the configuration, 0.16 from the base, 0.017 from the epochs — and the distance still to
cover is larger than all three combined. **1,898 lines from 139 pages is the ceiling**;
the next step is more Bernese material, not more tuning.

**Still true:** 0.218 is a real model, not a usable one (production HTR is 0.05–0.10).
No CER here should be quoted or compared outside this table, and nothing has been pushed
to the hub. `base_model` takes a registry id, a Zenodo DOI or a local path, validated at
submit (#76).

Open work was grouped into three epics when training still lived here. Training work
now continues in [training-atr-models](https://github.com/thodel/training-atr-models):

- **#49** — the training subsystem from "it runs" to "it is trustworthy": #52 is
  diagnosed and its **step-count guard has landed** (#72 — a run whose lines,
  batch size and epochs yield too few optimizer steps is refused between prepare
  and compile, before any GPU time, with the arithmetic in the error); then
  metric decomposition #55, 1..n datasets #40, chunked prepare #39, line-level
  sources #45, runbook + eval #37.
- **#41** (closed): TrOCR fine-tuning as the third backend, #42 (shared cropping) →
  #43 (contracts + argv) → #44 (the engine).
- **#48** — deployment robustness. Its two concrete children landed (#53 version
  assertions in the venv smoke test, #54 an environment check); the epic stays open
  because the pattern behind them — five failure modes in two days, every one the
  shell and the service having drifted apart — is not closed by two scripts.

**#30** (three of seven engines returning 500s in production, July) and **#32** (its
one diagnosed cause, party unable to load its safetensors) are closed.

Every surprise so far has had one shape: **something assumed, nothing checked, the
failure surfacing far from its cause.** The rule this subsystem already enforces — *no
silent success; a job with no readable CER is failed, not completed* — is that instinct
applied to results, and it held: all three runs completed honestly and reported real
numbers. What #52 showed is that **an honest number is not automatically a meaningful
one**: nothing between "submit" and "completed" asked whether the configuration could
possibly learn anything. The guards that exist protect the disk, the GPU, the
filesystem and the reporting; the next ones have to protect the *experiment*.

## Quickstart (dev)

```bash
bash scripts/make_venvs.sh gateway         # builds .venvs/gateway only
.venvs/gateway/bin/uvicorn atr_serving.app:app --reload
# in another shell:
curl localhost:8000/health
curl -H "X-API-Key: dev-insecure-change-me" localhost:8000/models
```

Run tests:

```bash
.venvs/gateway/bin/pytest
```

## Serving host: idhefix

This deployment is **custom-built for idhefix** (130.92.59.240, `hostname` `srv`,
2× A40), the serving box. The June 2026 probe, and the decisions derived from it, are
in [`docs/idhefix-environment.md`](docs/idhefix-environment.md). The state of both
machines as measured on 16.09.2026 is in
[`docs/INFRASTRUCTURE.md`](docs/INFRASTRUCTURE.md#hosts). To refresh the probe after
the box changes:

```bash
# ON idhefix (read-only, changes nothing):
bash scripts/probe_host.sh | tee idhefix-probe.txt
```

### What the box is

- **Ubuntu 24.04**, Threadripper PRO (48 threads), 251 GB RAM.
- **2× A40 (46068 MiB each)**, compute 8.6, driver **565.57.01 / CUDA 12.7**. Any cu12x
  `torch` wheel works, and there is no dependency on a system CUDA toolkit.
- **Python 3.12 only** (no 3.11), so all venvs use `python3.12`.
- **GPU 0 belongs to the neighbours' RAG service** (~10 GB), so our stack runs on
  GPU 1.
- **No passwordless sudo, docker socket denied** (June probe). Everything runs as
  `systemctl --user` units (linger is on), and the ModelManager spawns vLLM as **child
  subprocesses** rather than as root systemd units. Rootless **podman** is the
  container fallback, not docker.
- **`:8000/:8080/:9000/:11434/:80` are taken** (including Ollama and nginx). The
  gateway therefore listens on **`:8200`**, the engines on `:8201–:8203` and vLLM on
  `:8210+`. `:8204` belonged to the in-repo trainer, which is retired.
- `/` filled to **100 %** on 2026-08-06 and was cleared to ~660 G free by moving the
  HuggingFace cache to the research share. After the cleanup in #143 it was at 71 %
  (16.09.2026). **Do not set `HF_HOME`** —
  `~/.cache/huggingface/hub` is a symlink to
  `/mnt/wbkolleg_dh_1/Textrecognition_Training/hf_hub/hub`, so the *standard* path already
  resolves there and the cache is shared (the `hub/` level, #221). Setting `HF_HOME` re-routes downloads to a
  second location and re-downloads models that are already on disk (this cost 16 GB on
  2026-08-08 — **#48**).
- **The share is CIFS**, which refuses `chmod`, `utime` and symlinks to a non-owner.
  That has real consequences. It is why the trainer copies weights with `copyfile`
  rather than `copy2`, why `TMPDIR` must be on local disk, and why `pip` cannot
  *replace* an installed package when `TMPDIR` points at the share: installs succeed,
  upgrades fail with `EPERM`, and the venv silently keeps the old version. The full set
  of rules is in
  [`docs/INFRASTRUCTURE.md`](docs/INFRASTRUCTURE.md#cifs-rules-each-one-learned-the-hard-way).

### Setup principles

- One venv per engine family (`.venvs/{gateway,vllm,kraken,trocr,party}` on idhefix,
  all Python 3.12), each pinning its own cu12x `torch`. The training venvs
  (`kraken-train`, `vlm-train`, `trocr-train`) belong to training-atr-models on
  asteraix. The gateway venv has **no** ML deps — this isolation avoids the
  `torch`/`transformers` conflicts documented in `os-vlm-tester`'s README.
- vLLM: published wheel (pulls matching `torch`+CUDA), version pinned in
  `engines/vllm/requirements.txt`.
- kraken / trocr / party: separate venvs, separate pins; small models on GPU 1.
- **Pin both ends of every ML requirement.** `transformers>=4.57` in the VLM training
  venv resolved to **5.14.1** on its first real build — a major version the training
  script was not written against. Requirement files say which API surface their code
  targets; keep it that way.
- `scripts/make_venvs.sh` takes targets (`bash scripts/make_venvs.sh trocr`).
  **Never re-run it bare on a live box** — several requirement files are ranges, so a
  blanket run silently upgrades a serving engine under a running service.

Provisioning is documented in [`docs/DEPLOY.md`](docs/DEPLOY.md) (clone → venvs →
`.env` → prefetch → `systemctl --user` units → ufw).

## Training API

Training runs on asteraix, from
[training-atr-models](https://github.com/thodel/training-atr-models). Callers still use
`/train/*` on this gateway, which forwards every call there. This section describes the
API as callers see it. The trainer's internals, venvs and deploy rules are documented
in training-atr-models, and the path of a model from submission to `/models` is in
[`docs/INFRASTRUCTURE.md`](docs/INFRASTRUCTURE.md#how-a-trained-model-reaches-models).

`atr-train` (`:8204` on asteraix) pulls ground truth from
[dh-unibe](https://huggingface.co/dh-unibe) and runs the job on the card
`ATR_TRAIN_GPU` names (1 today). It registers the result in the shared registry on the
research share, **disabled** until something has actually served it.

| `engine` | what it trains | venv (on asteraix) | docs |
|---|---|---|---|
| `kraken` | recognition models via `ketos`, from scratch or fine-tuned from Zenodo | `.venvs/kraken-train` | [`docs/TRAINING.md`](docs/TRAINING.md) (runbook) · [`docs/TRAINING_PLAN.md`](docs/TRAINING_PLAN.md) (plan) |
| `vllm` | QLoRA fine-tunes of a Qwen3-VL base | `.venvs/vlm-train` | [`docs/VLM_TRAINING.md`](docs/VLM_TRAINING.md) |
| `trocr` | fine-tunes a TrOCR base (`VisionEncoderDecoderModel`) on line crops | `.venvs/trocr-train` | epic **#41** |

**One service, one queue, one GPU guard**, because idhefix had one GPU for training
when this was built. (asteraix has two; allocating them per job is
training-atr-models#12.) Two services would each enforce `max_concurrent=1` against
their own job list and start two runs into the same card. **One venv per backend**, because kraken 7.0.2 and a `transformers` new enough
for Qwen3-VL cannot share a dependency tree. The service resolves that by importing
neither: it spawns each job as a detached child of *that engine's* interpreter
(`src/atr_serving/training/backends.py` in the retired in-repo copy).

Both backends share the job envelope, the store, the state machine, the five stages, the
resource guards and the whole `prepare` stage. A backend supplies four stage bodies and a
params model — nothing else.

```bash
# on asteraix, in ~/Repo/training-atr-models
bash scripts/make_venvs.sh vlm-train            # only needed for the vllm backend
curl -s localhost:8204/health | jq .backends    # which backends this box can actually run
```

The gateway proxies `/train/*` to the training service at `ATR_TRAIN_URL`, which has
been `http://130.92.59.242:8204` on asteraix since 16.09.2026 (#137). **Callers reach
training only through this proxy**, with the same `X-API-Key` as recognition: the
trainer's allowlist (`ATR_TRAIN_ALLOWED_CLIENTS`) admits only idhefix and asteraix's
own loopback, because asteraix's `ufw` does not filter high ports. On idhefix, `ufw`
opens `:8200` to tei (according to the code comments, not re-measured) and, as the
promotion gate shows, to asteraix
([network and trust](docs/INFRASTRUCTURE.md#network-and-trust)).

The gateway authenticates itself to the trainer with a second, separate key,
`ATR_TRAIN_API_KEY`, which both machines must hold
([shared values](docs/INFRASTRUCTURE.md#shared-values)). If the trainer refuses it,
the caller gets `502`, not `401`. A trainer that does not answer
within `ATR_TRAIN_TIMEOUT_S` (20 s) is a `504` naming its URL; keep that below the bot's
own 30 s, or the bot times out first and blames this box.

- `GET /train/gpu` — the trainer's cards, always its own reading (a trainer without `/gpu` is a `502`).
- `GET /gpu` — this box's cards: the engines, the gateway's vLLM children and the vLLM budget (#139).
- `GET /discoveries[?verdict=&backend=&source=&since=]`, `GET /discoveries/{key}` — the model candidates the weekly discovery found and what was decided (#116): summary rows in the list, the whole entry by key (`hf:OWNER/MODEL`). Served from this checkout's `config/discovered.yaml`, which the Action proposes as a PR each week (`scripts/propose_catalogue.py`).
- `GET /engines`, `POST /engines/{name}/unload|load` — engine residency (#178): which `atr-*` unit runs and what it holds on the cards; `unload` stops an engine only when this gateway has no call to it in flight, its last call ended at least `ATR_ENGINE_UNLOAD_IDLE_S` (300 s) ago and its own `/health` is not busy, else `409`; logged with the peer and the MiB freed.
- Lazy engines (#298): an engine whose registry entry carries its own name and `residency: lazy` (today `party`) is started by the gateway with its next call and stopped by the reaper after `ATR_ENGINE_UNLOAD_IDLE_S` idle, under the same rules as `unload`. A call waits up to `ATR_ENGINE_WAKE_TIMEOUT_S` (180 s) for `/health`. It gets `503` when the card is leased (#474) or full after evicting lazy vLLM models. A lease that ends does not restart a lazy engine. `/health` marks it `lazy: true`, so `reachable: false` there is its resting state.
- `POST /headroom` `{model, ttl_s, holder}`, `POST /headroom/{id}/renew`, `DELETE /headroom/{id}`, `GET /headroom` — headroom lease (agentic_historian#473): frees the model's card of our own idle engines, longest idle first and only as many as needed, and **holds the lease itself**: a lease nobody renews within `ttl_s` (default 900 s, at most 3600) is restored by the gateway, also after a restart of its own (`ATR_HEADROOM_STATE_PATH`). Not enough even with all of them → `409` with the shortfall and nothing unloaded; another user's process is never a candidate; one lease per card. A restore that fails stays `restoring` and is retried every `ATR_HEADROOM_CHECK_S` (30 s). Lazy vLLM models on the card count as room (#248): the launch evicts them anyway, so the lease unloads engines only for what they cannot cover, and the answer names them under `manager_evicts` (the lease restores none of them).
- `GET /gpu/energy[?model=…]` — the power meter: watt-hours per card since the gateway started, from `power.draw` every 2 s (`ATR_POWER_SAMPLE_S`, 0 = off), the unwatched seconds, calls per model and foreign processes seen. A batch reads it before and after a model and subtracts; with `model`, it also names that model's card (#240).

| Endpoint | Returns | Use |
|---|---|---|
| `POST /train/jobs` | `202 {job_id, status, queued_reason}` | Submit a run. |
| `GET /train/jobs` | `{jobs: [...]}` | Recent runs, newest first. |
| `GET /train/jobs/{id}` | full job record | Status, stage, progress, metrics, error. |
| `GET /train/jobs/{id}/log?stage=train&lines=200` | `{lines: [...]}` | Tail one stage's log. |
| `GET /train/jobs/{id}/curve` | `training.json` | Per-epoch validation metrics (#38). |
| `POST /train/jobs/{id}/cancel` | job record | SIGTERM the run's process group. |
| `DELETE /train/jobs/{id}` | `{deleted: true}` | Drop artifacts; the record and the model survive. |

```
curl -H "X-API-Key: $ATR_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model_id":"kraken-thun-v1",
       "dataset":{"hf_repo":"dh-unibe/image-text_medieval-scripts_xiv-xv-xvi",
                  "train_projects":["GT_Thun-Training_(TEST-DEMO)"],
                  "eval_projects":["GT_Thun-Test_(DEMO_TEST)"]}}' \
  https://<gateway>/train/jobs
```

Training is **fire-and-forget**: the run is a detached process on asteraix and
outlives both this request and a restart of either service. Poll the job record.

**The dataset is checked against the hub before anything queues** (#46): the repo
exists, at the pinned revision; every named project is really a directory under
`data/<split>/`; the layout is parquet; and *the selection* — not the corpus —
fits the disk guard. A bad spec is a `400` listing every problem at once, instead
of a job that dies in prepare an hour into a download. Add `?verify_only=true` to
get that report without queueing anything:

```bash
curl -H "X-API-Key: $ATR_API_KEY" -H 'Content-Type: application/json' -d @job.json \
  'https://<gateway>/train/jobs?verify_only=true'
# {"valid": false, "checked": true,
#  "errors": ["project 'GT_Thun-Trainig' not found under data/train/ … Available: [...]"]}
```

An unreachable hub is **not** a bad spec: the job queues anyway with
`dataset_verified: false` and the reason, because the download happens when the
run starts — possibly hours later — and a network hiccup now should not cost the
submission.

There also exists a .parquet file with an altered xml_content in which all XML-Signatures beside <Textline> have been removed.

Add `"engine": "vllm"` (and VLM `params`) to submit a QLoRA fine-tune instead; the
envelope is otherwise identical.

Errors keep the trainer's status and detail, because they name their own fix —
`507` a full filesystem, `500` a `TMPDIR` on a network mount, `409` an
already-terminal job, `503` a backend whose venv was never built on the trainer's box,
`400` an engine with no backend at all. A gateway that cannot reach the trainer is
a `502` naming the URL, never a job id for a job that was not created.

Trained models are registered **disabled** in the shared registry, one file per model
(`registry/trained/ID.yaml` on the share; the retired in-repo trainer used the
gitignored `config/models.local.yaml`). The **promotion gate** (#36) is what advertises
them: after registering, the trainer posts one held-out validation page to the
gateway's `/ocr` with the new id, and only non-empty text flips the entry to
`enabled: true`. Empty text does not — a `200` with `""` is exactly how the
gateway used to answer for a model it could not run (#21). The gate goes through
the gateway rather than the engine, because "can this box serve it" is a question
about the path clients actually take.

Failing the gate does **not** fail the job: the model trained, scored and is
registered; it is simply not advertised. The VLM backend never even runs it and
says so — a LoRA adapter is unservable by vLLM 0.11 until `scripts/merge_loras.py`
bakes it into its base, which is a fact about serving, not about the run.

`GET /train/jobs/{id}/curve` returns the per-epoch record. It is built from the
checkpoint filenames (`checkpoint_<NN>-<val_metric>.ckpt`), because ketos renders
its metrics through `rich` and the captured log keeps the labels but none of the
numbers (#51) — there is no terminal width at which a progress bar becomes a
metrics log. kraken keeps the top 10 checkpoints, so the curve is the best epochs
rather than every epoch, and it says `complete: false` for that reason. Which
epochs survived is the signal worth having: late ones mean the run was still
improving when the epochs ran out, early ones mean it peaked and then got worse
— the distinction a single final CER hides completely.

### Publishing trained models to the HuggingFace Hub

The register stage leaves each model's best-run weights and a `metadata.json` in one
directory per model under `TrainerSettings.trained_root` — `~/atr-cache/trained/` by
default, and in production the research share, wherever `.env` points it.
`scripts/publish_to_hub.py` pushes those directories to `<org>/<model_id>`, generating
the model card from that metadata — CER/WER, dataset selection, hyperparameters, job id.

Each model is **linked to the ground truth it was trained on**: the card declares
every training corpus in the frontmatter's `datasets:` key, which is what makes
the model appear on the dataset's hub page and the dataset on the model's, and
`base_model:` does the same for a fine-tune's starting checkpoint. Because a job
trains on a few project directories out of a 6.6 TB corpus, the repo id never
travels alone — the card names the training and evaluation projects, the seeded
split when there are no held-out projects, the pinned revision, and how many pages
and lines the selection actually yielded. The machine-readable `model-index`
score names the evaluated slice as its `config`; with several datasets it is
omitted entirely, because one CER over the union of their validation splits is
not a result *on* any one of them.

It needs `huggingface_hub`, which the gateway venv deliberately does not have, so
run it **on idhefix**, from the old training venv in this checkout. training-atr-models
has no copy of the script yet (moving it is training-atr-models#6), and #143 plans to
remove this venv after the v5 acceptance run: whichever comes first decides where
publishing runs next.

```bash
.venvs/kraken-train/bin/hf auth login
.venvs/kraken-train/bin/python scripts/publish_to_hub.py --list
.venvs/kraken-train/bin/python scripts/publish_to_hub.py --dry-run
.venvs/kraken-train/bin/python scripts/publish_to_hub.py
```

`--only ID`, `--engine kraken vllm`, `--org`, `--prefix`, `--license` and `--force`
narrow or adjust the run. Repos are created **private** unless `--public` is
passed, and no licence is written into the card unless `--license` names one:
making a model public, and under which terms, is not a decision the script takes.
A successful push is recorded in the model's `metadata.json`, so a second run is a
no-op — until that model is retrained, which rewrites the record and republishes.
A model directory without `metadata.json` is reported and skipped, never uploaded:
weights whose provenance and error rate cannot be stated do not belong on the hub.

**Nothing has been published yet, and that is the tool working.** The first
`--dry-run` on the box (2026-08-08) planned both registered models, skipped an
unregistered directory (**#50**), and reported CERs of 0.71 and 0.47 — numbers that
belong in an issue, not on a model card. Publishing is a manual step precisely so
that judgement happens; it stays blocked on **#52**, which decides whether those CERs
measure the models or the ground truth. Run `--list` and `--dry-run` first, always:
neither contacts the hub, so neither needs `hf auth login`.

## Recognition API — page-level & line-level

All recognition endpoints require the `X-API-Key` header and take the page as a
multipart `image` field.

| Endpoint | Returns | Use |
|---|---|---|
| `POST /ocr` | `{text, confidence, model, version}` | Full-page transcription, minimal shape (the `agentic_historian` `KrakenHTTPClient` UX). |
| `POST /recognize` | full `RecognitionResult` (`text`, per-line `lines[]`, `segmented_by`, `timing_ms`, `version`) | Full-page transcription with per-line detail. |
| `POST /segment` | `{lines: [{order, bbox, baseline, …}], segmented_by, segmentation_id}` | Baselines/polygons only (kraken) — for client-side orchestration. |

**Confidence per line.** kraken gives its mean character confidence. TrOCR and a
line-level VLM give the **mean probability of the tokens they generated** for the
line (TrOCR from its beam scores, a VLM from vLLM's `logprobs`); the page's
`confidence` is the mean over its lines. A page-level VLM and party give none
(`null`). Each number is its model's own: compare two readings by it only when the
same `model` made both (escriptorium#32). Whether it tracks a line's error is a
measurement still to be made, not something the number promises.

### Full-page TrOCR — auto-segment (the supported path)

TrOCR models are **line-level**, but you do **not** segment yourself. Pass a
`trocr-*` model to `POST /ocr` **or** `POST /recognize` and the gateway
auto-segments internally:

> kraken baseline segmentation → crop each line → TrOCR per line → reassemble
> lines top-to-bottom (by `order`), joined with `\n`.

So a full-page TrOCR transcription is one call:

```
curl -H "X-API-Key: $ATR_API_KEY" \
     -F image=@page.jpg -F model=trocr-kurrent-xvi-xvii \
     https://<gateway>/ocr
```

`/ocr` supports **kraken** (the engine transcribes the page) and **trocr** (the
gateway auto-segments). Other engines (party, line-level vLLM) return `400` — use
`/recognize`, which auto-segments those too and returns the full per-line result.

### Manual line-level (optional)

### One segmentation per page, and a name for it (#205)

`/segment` costs **9.0 s for a 79-line page** (measured on tei,
agentic_historian#404), and a line-level reading pays it. An ensemble page asks
for several — the `missiven` run of 2026-10-09 planned *three* TrOCR models for
one page, so the same pixels were segmented three times before a line was read.

Nothing about a segmentation depends on which model will read the lines, so the
gateway keeps it per page (`segcache_entries`, `segcache_ttl_s`; `0` entries
switches sharing off). It is **single-flight**, not merely a cache: a caller's
ensemble runs its engines concurrently, so two line-level readings of one page
start within milliseconds, and a plain cache would have both miss and save
nothing in exactly the case it was built for.

Every reading names the geometry it was made from, in `segmentation_id`:

* two readings carry the **same** id if and only if they sat on the same lines —
  which is what decides whether comparing them *per line* means anything;
* `null` says these lines did not come from a shared segmentation. That is a
  different fact from "from a different one", and it is the honest answer for an
  engine that segments inside itself (kraken's `/ocr`) or not at all (party, a
  page-level vLLM).

The `null` is the useful part of an unfinished story. kraken's internal
segmentation is the one its recognition quality was measured on, so this change
does **not** replace it — that would be an unmeasured change to kraken's
results. Until that decision is taken (#205), a kraken reading and a TrOCR
reading of the same page carry different ids, which is precisely the fact that
makes a per-line comparison between them meaningless today. It is now visible
instead of implicit.

To own segmentation/cropping yourself: `POST /segment` for ordered baselines,
crop the lines, then send each line image to `POST /recognize` with the `trocr-*`
model. `/segment` returns lines in reading order (`order` ascending) — preserve
that order when reassembling.

### Error semantics — fail loudly

| Situation | Response |
|---|---|
| Unknown model id (not registered, not a raw Zenodo ref) | `404`, naming the model and listing known ids |
| Engine unreachable / failed to load the model | `502`, with the engine's reason |
| vLLM model does not fit on its card | `503` + `Retry-After`, naming free and needed MB; `GET /gpu` shows what holds it |
| Wrong engine for `/ocr` (party, line-level vLLM) | `400` → use `/recognize` |
| Page with no detected lines | `200`, `text: ""`, **`lines: 0`** |

`/ocr` never answers `200 {"text": ""}` because a model could not be run — an
empty `text` with `lines: 0` means the page genuinely had no detected lines. A
registered id (see `GET /models`) or a raw Zenodo ref (`10.xxxx/zenodo.NNNN`,
or a bare record id) is accepted; anything else is a `404`.

## The client consumers install

`clients/python/` is the `atr-client` package — the one client `agentic_historian`
and `outremer` install, pinned to a commit of this repository (see
[`clients/python/README.md`](clients/python/README.md)). It is tested here against
the real app, so a route change that would break a consumer fails this
repository's CI first.

## Security

Three machines on the university network (tei, idhefix and asteraix), no TLS. Two
static keys travel in the `X-API-Key` header:

- **`ATR_API_KEY`** lets callers into this gateway: agentic_historian on tei, the
  ATR-MCP, and asteraix's promotion gate.
- **`ATR_TRAIN_API_KEY`** lets this gateway into the trainer on asteraix.

A leak of one key opens only one direction. On idhefix, only the gateway listens beyond
loopback; the engines and vLLM bind `127.0.0.1`. On asteraix, `ufw` does not filter high
ports, so the trainer checks its key and a client allowlist itself. What protects each
connection is described in
[`docs/INFRASTRUCTURE.md`](docs/INFRASTRUCTURE.md#network-and-trust).

## Layout

```
config/models.yaml          model registry (single source of truth)
config/models.local.yaml    gitignored legacy overlay: the retired trainer's registrations, still read until #143
src/atr_serving/            gateway (FastAPI, no ML deps)
  training/                 in-repo training core (retired; training-atr-models carries it on)
    runner_base.py            the stage lifecycle + the shared prepare stage
    backends.py               engine → runner module + venv
    contracts.py              the engine-agnostic job envelope
engines/                    per-engine services, one venv each
  kraken_svc/ trocr_svc/ party_svc/ vllm/     recognition
  kraken_train_svc/         the retired in-repo training service + the kraken backend
  vlm_train_svc/            the VLM (QLoRA) backend
deploy/systemd/             unit files for idhefix: gateway and engines
docs/INFRASTRUCTURE.md      both machines, the share, the values they must agree on
scripts/                    venv builder, model prefetch, LoRA merge, hub publishing
eval/                       evaluation harness (ported from os-vlm-tester)
tests/                      443 tests; none need a GPU or the network
```
