#!/usr/bin/env python3
"""Measure what a served model actually holds, and write it into the registry.

`config/models.yaml` carried one comment for a year — *vram_mb values are rough
estimates* — and for most of that year it was harmless: the field fed the
resident-set budget, and a wrong number cost an unnecessary eviction. Since #127
it decides `--gpu-memory-utilization` for every vLLM launch, so the estimate is
load-bearing in both directions (#130):

- **too low** — vLLM starts, spends a minute loading the weights, and dies
  computing a KV cache. The message names neither the model nor the cause. That
  is the failure of 2026-09-14: a hand-set 0.35 came up 30 MiB short.
- **too high** — the launch is refused before it starts, or a resident model is
  evicted that did not need to be.

None of the values were ever measured. `qwen3vl-german-xix-v1` declares 12000
against 8.3 GB of merged bf16 weights on disk; the two 8B entries declare 18000;
every kraken entry declares 500 regardless of model.

## What this measures, and what it deliberately does not

The obvious method — `nvidia-smi --query-compute-apps=pid,used_memory` against
the vLLM pid — measures the wrong thing on its own. vLLM **claims**
`gpu_memory_utilization` of the card and fills whatever is left after the weights
with KV cache, so that number is the grant the launcher just computed. Measuring
it and feeding it back into `vram_mb` would close a circle around the launcher's
own arithmetic and look like a measurement while doing so.

The figure that belongs in `vram_mb` is the **weights**, which are fixed by the
checkpoint. vLLM reports them itself while profiling, together with the KV cache
it got for them. So this tool reads both:

- `nvidia-smi`, through the gateway's own `GET /gpu`, for the resident total —
  a cross-check on the grant, recorded but never written into `vram_mb`.
- the gateway's journal, for vLLM's memory-profiling line — the weights/KV split.

The ratio between them is what calibrates `manager.KV_HEADROOM`, the 1.6 that was
fitted to a single model. Note what the ratio is *not*: a successful launch's KV
cache is what was **left over**, an upper bound on what vLLM needed, not the need
itself. Only a failed launch states the need ("2.25 GiB KV cache is needed"). A
model whose measured KV cache is thin is worth re-running at a lower utilisation
to find its floor; this tool will not pretend to have found it.

## Running it

On the serving box, against the running gateway, one model at a time (they are
`lazy` and LRU-evicted, so a second would displace the first):

    python scripts/measure_vram.py --from-journal --write   # past launches, loads nothing
    python scripts/measure_vram.py --model qwen3vl-german-xix-v1
    python scripts/measure_vram.py --all --write     # every vllm entry, in turn
    python scripts/measure_vram.py --report          # what is measured so far
    python scripts/measure_vram.py --check           # CI gate, reads nothing live

`--from-journal` is the one to run first, and on a box that serves traffic the
only one: every launch the gateway ever made is in its journal with vLLM's own
account of it, so nothing has to be loaded — and loading a model on the serving
box evicts whatever a caller is using (tei got 502s from exactly that, 22.09.).

`--write` patches `config/models.yaml` in place, textually, so the file keeps its
comments. `--check` needs no GPU and no gateway: it re-reads the measurements
already in the registry and fails when `vram_mb x KV_HEADROOM` no longer buys
what a measured launch needed — the shortfall that would otherwise be
discovered by a launch.

## What the journal showed (12.12.2026, 260 launches since 07.08.)

A launch needs its weights, an **overhead** that does not scale with them, and
the KV cache of one `max_model_len` request. The overhead is the grant
(`gpu_memory_utilization` x 44.45 GiB, the A40 as vLLM counts it) less weights
less KV cache, and it repeats to the hundredth of a GiB across launches at
different utilisations: 4.74 GiB for the 4B Qwen3-VL fine-tunes on vLLM 0.11,
2.10 for the 4B Qwen3.5 on 0.29, 1.39 for Gemma 4 E4B, 0.49 for Apertus 8B.
So the issue's plan — `vram_mb` := the weights, times 1.6 — would have broken
the Qwen3-VL models: 8797 x 1.6 = 14075 MiB against 8797 + 4854 + 2304 = 15955
needed. They launch today because their `vram_mb` (12000) is not the weights.

## A caveat worth reading before trusting the split

The journal patterns below were written from vLLM's source and from the failure
messages this repo has recorded (docs/GERMAN_XIX_MODELS.md), **not** verified
against a live run of the vLLM versions in `.venvs/`. If a pattern does not
match, the tool records `weights_mib: null` and says so rather than guessing a
split. A number invented here would be worse than the estimate it replaces,
because it would carry the word "measured".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "config" / "models.yaml"

sys.path.insert(0, str(ROOT / "src"))


def gateway_defaults() -> tuple[str, str | None]:
    """``(base URL, api key)`` from the gateway's own settings.

    Asked of :class:`atr_serving.config.Settings` rather than hardcoded, because
    hardcoding got it wrong: this script shipped with ``http://127.0.0.1:8000``
    while the gateway has lived on **8200** since the beginning — :8000 is taken
    on idhefix, and `config.py` says so in a comment three lines above the field.
    ``Settings`` also reads ``.env``, so the API key comes from the same place the
    service gets it and does not have to be pasted onto a command line.

    Falls back to the documented port and ``ATR_API_KEY`` when ``atr_serving``
    cannot be imported — a bare checkout without the gateway venv, where
    ``--report`` and ``--check`` still work and need neither.
    """
    try:
        from atr_serving.config import get_settings
    except Exception:  # noqa: BLE001 — no gateway venv; the offline modes still run
        return "http://127.0.0.1:8200", os.environ.get("ATR_API_KEY") or None
    settings = get_settings()
    key = getattr(settings, "api_key", None)
    return f"http://127.0.0.1:{settings.port}", key or None

#: The unit whose journal carries vLLM's stdout. `manager._launch` runs
#: `subprocess.Popen(cmd, env=env)` without capturing, so the child's output is
#: inherited by the gateway and lands in the gateway's journal.
GATEWAY_UNIT = "atr-gateway.service"

#: Seconds to wait for a lazy model to become resident after the warm request.
WARM_TIMEOUT_S = 300

#: `manager.KV_HEADROOM`, restated rather than imported: this script runs from a
#: checkout without the package installed, and the number is what is being
#: judged, so it should be visible in the file that judges it.
KV_HEADROOM = 1.6



# ── parsing vLLM's own account of its memory ────────────────────────────────
GIB = 1024

#: vLLM >= 0.9 logs one sentence with the whole split. The wording has been
#: stable across 0.9–0.11; the numbers are GiB.
_SENTENCE = re.compile(
    r"total_gpu_memory\s*\(([\d.]+)GiB\)\s*x\s*gpu_memory_utilization\s*\(([\d.]+)\)"
    r".*?model weights take\s*([\d.]+)GiB"
    r".*?KV Cache is\s*([\d.]+)GiB",
    re.IGNORECASE | re.DOTALL,
)

#: The key=value form of the same thing, emitted by the v1 engine's profiler.
_KV_PAIRS = re.compile(
    r"total_gpu_memory=([\d.]+)GiB.*?"
    r"kv_cache_size=([\d.]+)GiB.*?"
    r"gpu_memory_utilization=([\d.]+)",
    re.IGNORECASE | re.DOTALL,
)

#: Two separate lines, the oldest form still worth reading.
_WEIGHTS_ONLY = re.compile(r"Model loading took\s*([\d.]+)\s*GiB", re.IGNORECASE)
_KV_ONLY = re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB", re.IGNORECASE)

_MAX_MODEL_LEN = re.compile(r"--max-model-len[=\s]+(\d+)")


@dataclass
class Profile:
    """The split vLLM reported, in MiB. Any field may be None."""

    weights_mib: int | None = None
    kv_cache_mib: int | None = None
    gpu_memory_utilization: float | None = None
    max_model_len: int | None = None
    #: Which pattern matched, so a surprising number can be traced to its line.
    source: str | None = None


def _mib(gib: str) -> int:
    return int(round(float(gib) * GIB))


def parse_profile(log: str) -> Profile:
    """The weights/KV split from a stretch of gateway journal, if it is in there.

    Returns an empty :class:`Profile` rather than raising: a vLLM whose wording
    we do not know is a gap in this tool, not a failed measurement of the card,
    and the caller still has the `nvidia-smi` total to record.
    """
    profile = Profile()
    if match := _MAX_MODEL_LEN.search(log):
        profile.max_model_len = int(match.group(1))

    if match := _SENTENCE.search(log):
        profile.gpu_memory_utilization = float(match.group(2))
        profile.weights_mib = _mib(match.group(3))
        profile.kv_cache_mib = _mib(match.group(4))
        profile.source = "sentence"
        return profile

    if match := _KV_PAIRS.search(log):
        profile.kv_cache_mib = _mib(match.group(2))
        profile.gpu_memory_utilization = float(match.group(3))
        profile.source = "key=value"
        # The pair form does not carry the weights; the separate line may.
        if weights := _WEIGHTS_ONLY.search(log):
            profile.weights_mib = _mib(weights.group(1))
        return profile

    weights, kv = _WEIGHTS_ONLY.search(log), _KV_ONLY.search(log)
    if weights or kv:
        profile.weights_mib = _mib(weights.group(1)) if weights else None
        profile.kv_cache_mib = _mib(kv.group(1)) if kv else None
        profile.source = "separate lines"
    return profile


# ── talking to the running gateway ──────────────────────────────────────────
def _client(gateway: str, api_key: str | None):
    import httpx

    headers = {"X-API-Key": api_key} if api_key else {}
    return httpx.Client(base_url=gateway, headers=headers, timeout=WARM_TIMEOUT_S)


#: How long to wait for the gateway to answer before giving up. `create_app`
#: calls `RegistryWatch.start`, which blocks on the share for up to
#: `startup_wait_s` (10 s) — and uvicorn binds the port only after the import
#: returns. So the documented order in DEPLOY.md (restart, then measure) reaches
#: a socket nobody is listening on yet, and the first live run died on exactly
#: that. Generous, because the share is the slow part and a CIFS mount that is
#: reconnecting takes longer than the timeout it is given.
GATEWAY_WAIT_S = 90


def wait_for_gateway(client, timeout: float = GATEWAY_WAIT_S) -> None:
    """Block until ``/health`` answers, or say plainly that nothing is there.

    A connection refused right after a restart is not an error, it is the
    gateway still importing. A connection refused ninety seconds later is a
    service that did not come up, and the difference has to reach the operator
    as two different sentences rather than one stack trace.
    """
    import httpx

    deadline = time.monotonic() + timeout
    said = False
    while True:
        try:
            if client.get("/health", timeout=5).status_code < 500:
                if said:
                    print("  gateway is up")
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() >= deadline:
            raise SystemExit(
                f"the gateway at {client.base_url} did not answer within "
                f"{timeout:.0f}s. Is it running? `systemctl --user status "
                "atr-gateway`, and `journalctl --user -u atr-gateway -n 50` for "
                "why it stopped.")
        if not said:
            print(f"  waiting for the gateway at {client.base_url} "
                  "(it blocks on the share while starting) …")
            said = True
        time.sleep(2)


def warm(client, model_id: str) -> None:
    """Make the model resident by sending one small page through ``/recognize``.

    What this does and does not achieve, because the first live run made the
    difference matter: ``_ensure_vllm_port`` runs **before** any segmentation, so
    the model becomes resident whatever the image contains — and residency is
    what the measurement needs, since vLLM allocates the weights and sizes the KV
    cache while its engine starts.

    A ``level: line`` model then reads whatever kraken segmented, so a blank page
    would reach the engine zero times. The bars below are there to give the
    segmenter something to find; if it finds nothing the measurement still holds,
    it is only missing a forward pass.

    **The field is ``image``**, which is what `routes.recognize` declares
    (``image: UploadFile = File(...)``). It was ``file`` here, and the gateway
    answered 422 to every warm request — a client written without reading the
    endpoint it calls.
    """
    import io

    from PIL import Image, ImageDraw

    page = Image.new("RGB", (900, 300), "white")
    draw = ImageDraw.Draw(page)
    for top in (60, 130, 200):                  # three dark bars: no font needed
        draw.rectangle([80, top, 820, top + 18], fill="black")
    buf = io.BytesIO()
    page.save(buf, format="PNG")
    buf.seek(0)
    response = client.post(
        "/recognize",
        files={"image": ("warm.png", buf, "image/png")},
        data={"model": model_id},
    )
    if response.status_code >= 400:
        raise SystemExit(
            f"warm request for {model_id} failed: {response.status_code} "
            f"{response.text[:400]}"
        )


def resident_total_mib(client) -> tuple[int, int | None, list[int]]:
    """``(MiB held by this gateway's vLLM children, gpu index, pids)``.

    From `GET /gpu`, which already separates the gateway's own vLLM children from
    the engines on the same card — the distinction this measurement stands or
    falls on, and one this script must not reimplement.
    """
    payload = client.get("/gpu").json()
    vllm = payload.get("vllm", {})
    pids = set(vllm.get("pids") or [])
    gpu = vllm.get("gpu")
    total = 0
    for card in payload.get("cards", []):
        if gpu is not None and card.get("index") != gpu:
            continue
        for process in card.get("processes", []):
            if process.get("pid") in pids:
                total += int(process.get("used_mib") or 0)
    return total, gpu, sorted(pids)


def journal_since(when: datetime, unit: str = GATEWAY_UNIT) -> str:
    """The gateway's journal from ``when``, or '' when journalctl cannot say."""
    stamp = when.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    return read_journal(["--since", stamp], unit)


def read_journal(extra: list[str], unit: str = GATEWAY_UNIT) -> str:
    """The gateway's journal, user unit first.

    The gateway runs as a **user** unit on idhefix (`systemctl --user`), and
    `journalctl -u` without `--user` reads the system journal, where it has never
    written a line. That is why the one measurement taken before 12.12.2026 says
    "no profiling line in the journal": the line was there, in the other journal.
    The system journal stays as the fallback for a box that runs it as a system
    service.
    """
    for scope in (["--user"], []):
        try:
            out = subprocess.run(  # noqa: S603
                ["journalctl", *scope, "-u", unit, *extra, "--no-pager", "-o", "cat"],
                capture_output=True, text=True, timeout=120, check=False)
        except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
            print(f"  journal unreadable ({type(exc).__name__}: {exc}); "
                  "the weights/KV split will be missing", file=sys.stderr)
            return ""
        if out.stdout.strip() and "-- No entries --" not in out.stdout[:200]:
            return out.stdout
    return ""


# ── launches, one by one ────────────────────────────────────────────────────
#: The line `manager.start` writes before each `vllm serve`; it opens a launch.
_LAUNCH = re.compile(r"Launching vLLM: (?P<cmd>.*)$")
_SERVED_NAME = re.compile(r"--served-model-name[=\s]+(\S+)")
_UTIL = re.compile(r"--gpu-memory-utilization[=\s]+([\d.]+)")
_VENV = re.compile(r"\.venvs/([^/\s]+)/bin/vllm")
#: vLLM's own account of the card (0.2x and later): "(25.72/44.45 GiB".
_CARD = re.compile(r"Free memory on device \(\s*[\d.]+\s*/\s*([\d.]+)\s*GiB")
#: What a launch that came up short says it needed.
_KV_NEEDED = re.compile(r"\(([\d.]+) GiB KV cache is needed")
_ENGINE_UP = re.compile(r"init engine \(profile, create kv cache", re.IGNORECASE)
_FAILED = re.compile(r"ValueError|OutOfMemoryError|out of memory|"
                     r"Engine core initialization failed", re.IGNORECASE)

#: An A40 as vLLM counts it, for launches whose vLLM does not print the card.
#: Read from 136 launches on idhefix that did (all 44.45 GiB).
A40_GIB = 44.45


@dataclass
class Launch:
    """One `vllm serve` as the journal recorded it."""

    model: str
    venv: str | None
    utilisation: float | None
    max_model_len: int | None
    weights_mib: int | None = None
    kv_cache_mib: int | None = None
    kv_needed_mib: int | None = None
    card_mib: int | None = None
    failed: bool = False
    #: Set at vLLM's "init engine ... took" line. After it the launch is up, and a
    #: ValueError days later in the same journal belongs to a request, not to it.
    up: bool = False

    @property
    def ok(self) -> bool:
        return (not self.failed and self.kv_needed_mib is None
                and bool(self.weights_mib) and bool(self.kv_cache_mib)
                and self.utilisation is not None)

    def overhead_mib(self, card_mib: int) -> int | None:
        """The grant less weights less KV cache, or None for a failed launch."""
        if not self.ok:
            return None
        return int(round(self.utilisation * (self.card_mib or card_mib)
                         - self.weights_mib - self.kv_cache_mib))


def parse_launches(log: str) -> list[Launch]:
    """Every launch in a stretch of journal, in order.

    A launch runs from its "Launching vLLM" line to the next one. A line that
    belongs to no launch (the journal before the first) is ignored.
    """
    launches: list[Launch] = []
    for line in log.splitlines():
        if match := _LAUNCH.search(line):
            cmd = match.group("cmd")
            name = _SERVED_NAME.search(cmd)
            util = _UTIL.search(cmd)
            mml = _MAX_MODEL_LEN.search(cmd)
            venv = _VENV.search(cmd)
            launches.append(Launch(
                model=name.group(1) if name else "?",
                venv=venv.group(1) if venv else None,
                utilisation=float(util.group(1)) if util else None,
                max_model_len=int(mml.group(1)) if mml else None))
            continue
        if not launches:
            continue
        cur = launches[-1]
        if cur.up:
            continue
        if _ENGINE_UP.search(line):
            cur.up = True
            continue
        if cur.weights_mib is None and (m := _WEIGHTS_ONLY.search(line)):
            cur.weights_mib = _mib(m.group(1))
        if cur.kv_cache_mib is None and (m := _KV_ONLY.search(line)):
            cur.kv_cache_mib = _mib(m.group(1))
        if cur.card_mib is None and (m := _CARD.search(line)):
            cur.card_mib = _mib(m.group(1))
        if m := _KV_NEEDED.search(line):
            cur.kv_needed_mib = _mib(m.group(1))
        if _FAILED.search(line):
            cur.failed = True
    return launches


def summarise(launches: list[Launch], model_id: str) -> dict | None:
    """One registry measurement from every launch of ``model_id``, or None.

    The **most recent** successful launch decides weights, KV cache, settings and
    overhead: a vLLM upgrade changes the overhead (the 4B Qwen3.5 went from 4.7
    to 2.1 GiB with one), and the box runs what it runs now. The stated KV need
    comes from the most recent failure in the same venv: at the same
    ``max_model_len`` as it stands, at a longer one scaled down to this one. One
    request's cache grows with its tokens, so 2304 MiB at 16384 is 1152 at 8192;
    if part of it does not (a hybrid model), the result is a little low, and a
    need that is a little low refuses nothing that would have run (#294). Never
    scaled up, where the same error would.
    """
    mine = [x for x in launches if x.model == model_id]
    ok = [x for x in mine if x.ok]
    if not ok:
        return None
    last = ok[-1]
    card = last.card_mib or next((x.card_mib for x in reversed(launches) if x.card_mib),
                                 _mib(str(A40_GIB)))
    stated = [x for x in reversed(mine) if x.kv_needed_mib and x.venv == last.venv]
    needed = next((x.kv_needed_mib for x in stated
                   if x.max_model_len == last.max_model_len), None)
    scaled = ""
    if needed is None and last.max_model_len:
        longer = next((x for x in stated if (x.max_model_len or 0) > last.max_model_len), None)
        if longer is not None:
            needed = math.ceil(longer.kv_needed_mib * last.max_model_len / longer.max_model_len)
            scaled = (f"; KV need scaled from {longer.kv_needed_mib} MiB stated at "
                      f"{longer.max_model_len} tokens")
    same_venv = [x.overhead_mib(card) for x in ok if x.venv == last.venv][-10:]
    spread = max(same_venv) - min(same_venv)
    return {
        "weights_mib": last.weights_mib,
        "overhead_mib": last.overhead_mib(card),
        "kv_cache_mib": last.kv_cache_mib,
        "kv_needed_mib": needed,
        "max_model_len": last.max_model_len,
        "gpu_memory_utilization": last.utilisation,
        "card_mib": card,
        "vllm_venv": last.venv,
        "launches": len(ok),
        "note": (f"vLLM from .venvs/{last.venv}; overhead over the last "
                 f"{len(same_venv)} launches in it varies by {spread} MiB{scaled}"),
    }


# ── the registry ────────────────────────────────────────────────────────────
def load_registry() -> list[dict]:
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))["models"]


def write_measurement(text: str, model_id: str, measurement: dict) -> str:
    """Put ``vram_measured`` under ``model_id`` in the raw YAML, comments intact.

    Textual rather than a load/dump round trip. `config/models.yaml` is as much
    commentary as data — every non-obvious field carries the incident that put it
    there — and PyYAML would drop all of it. Twelve entries do not justify a new
    dependency, and a rewrite that silently deletes the file's reasoning is
    exactly the kind of quiet loss this issue is about.
    """
    lines = text.splitlines(keepends=True)
    start = _entry_start(lines, model_id)
    if start is None:
        raise KeyError(f"no entry '- id: {model_id}' in {REGISTRY.name}")
    end = _entry_end(lines, start)

    indent = _field_indent(lines, start, end)
    block = [f"{indent}vram_measured:\n"]
    for key, value in measurement.items():
        if value is None:
            continue
        block.append(f"{indent}  {key}: {_scalar(value)}\n")

    # Drop an earlier measurement of this model before inserting the new one, so
    # a re-run replaces rather than stacks.
    body = list(range(start + 1, end))
    if span := _measured_span(lines, start, end):
        body = [i for i in body if not span[0] <= i < span[1]]

    kept = [lines[i] for i in body]
    anchor = _insert_after(kept, indent)
    return "".join(lines[:start + 1] + kept[:anchor] + block + kept[anchor:] + lines[end:])


def _entry_start(lines: list[str], model_id: str) -> int | None:
    for i, line in enumerate(lines):
        if re.match(rf"\s*-\s+id:\s*{re.escape(model_id)}\s*$", line.rstrip()):
            return i
    return None


def _entry_end(lines: list[str], start: int) -> int:
    for i in range(start + 1, len(lines)):
        if re.match(r"\s*-\s+id:\s", lines[i]):
            return i
    return len(lines)


def _field_indent(lines: list[str], start: int, end: int) -> str:
    for line in lines[start + 1:end]:
        if line.strip() and not line.lstrip().startswith("#"):
            return line[: len(line) - len(line.lstrip())]
    # `- id: x` alone: fields sit two past the dash.
    dash = lines[start].index("-")
    return " " * (dash + 2)


def _measured_span(lines: list[str], start: int, end: int) -> tuple[int, int] | None:
    for i in range(start + 1, end):
        if re.match(r"\s*vram_measured:\s*$", lines[i]):
            indent = len(lines[i]) - len(lines[i].lstrip())
            for j in range(i + 1, end):
                stripped = lines[j].strip()
                if stripped and len(lines[j]) - len(lines[j].lstrip()) <= indent:
                    return (i, j)
            return (i, end)
    return None


def _insert_after(kept: list[str], indent: str) -> int:
    """Index to insert at: right after ``vram_mb``, else at the end of the entry."""
    for i, line in enumerate(kept):
        if re.match(rf"{re.escape(indent)}vram_mb:\s", line):
            return i + 1
    trailing = len(kept)
    while trailing > 0 and not kept[trailing - 1].strip():
        trailing -= 1
    return trailing


def _scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    # Bare only when YAML reads it back as this same string: 2026-12-12 bare is a
    # date, and the schema's `measured_at: str` refuses a date (it did, 12.12.).
    if re.fullmatch(r"[A-Za-z0-9_.:+\-]+", text) and yaml.safe_load(text) == text:
        return text
    return json.dumps(text)


# ── the three modes ─────────────────────────────────────────────────────────
def measure(model_id: str, gateway: str, api_key: str | None, gpu_hint: int | None) -> dict:
    started = datetime.now(timezone.utc)
    with _client(gateway, api_key) as client:
        wait_for_gateway(client)
        print(f"  warming {model_id} …")
        warm(client, model_id)
        # The engine reports its profile while starting; the journal needs a
        # moment to have it before we read back.
        time.sleep(2)
        total, gpu, pids = resident_total_mib(client)

    log = journal_since(started)
    summary = summarise(parse_launches(log), model_id)
    if summary is None:
        # No launch line (the model was already resident) or a wording we do not
        # know: fall back to whatever split the stretch of journal carries.
        profile = parse_profile(log)
        if profile.source is None:
            print("  no vLLM memory-profiling line in the journal — "
                  "recording the total only, weights/KV left null", file=sys.stderr)
        summary = {
            "weights_mib": profile.weights_mib,
            "kv_cache_mib": profile.kv_cache_mib,
            "max_model_len": profile.max_model_len,
            "gpu_memory_utilization": profile.gpu_memory_utilization,
            "note": None if profile.source else "no profiling line in the journal",
        }

    return {
        "total_mib": total,
        **summary,
        "host": socket.gethostname(),
        "measured_at": started.date().isoformat(),
        "gpu": gpu if gpu is not None else gpu_hint,
        "source": "warm",
        "_pids": pids,
    }


def from_journal(models: list[dict]) -> dict[str, dict]:
    """A measurement for every registered vLLM model the journal has launched.

    Loads nothing. The date is the day of the run, not of the launches: the
    figures describe the vLLM the box runs now (see :func:`summarise`).
    """
    launches = parse_launches(read_journal([]))
    print(f"{len(launches)} launches in the journal")
    results = {}
    for spec in models:
        if spec.get("engine") != "vllm":
            continue
        summary = summarise(launches, spec["id"])
        if summary is None:
            continue
        results[spec["id"]] = {
            **summary,
            "host": socket.gethostname(),
            "measured_at": datetime.now(timezone.utc).date().isoformat(),
            "gpu": spec.get("gpu_affinity"),
            "source": "journal",
        }
    return results


def _needed(measured: dict) -> tuple[int | None, bool]:
    """``(MiB a launch needs, whether the KV term is in it)`` — see
    ``registry.VramMeasurement.needed_mib``, restated for the same reason as
    :data:`KV_HEADROOM`."""
    weights, overhead = measured.get("weights_mib"), measured.get("overhead_mib")
    if weights is None or overhead is None:
        return None, False
    kv = measured.get("kv_needed_mib")
    return weights + overhead + (kv or 0), kv is not None


def report(models: list[dict]) -> None:
    print(f"{'model':<44} {'vram_mb':>7} {'weights':>7} {'overh.':>6} {'KV need':>7} "
          f"{'needs':>6} {'buys':>6} {'min vram_mb':>11}  source")
    for spec in models:
        measured = spec.get("vram_measured")
        declared = spec.get("vram_mb")
        if not measured:
            print(f"{spec['id']:<44} {declared or '—':>7} {'—':>7} {'—':>6} {'—':>7} "
                  f"{'—':>6} {'—':>6} {'—':>11}  estimate, never measured")
            continue
        needed, complete = _needed(measured)
        buys = int(declared * KV_HEADROOM) if declared else None
        least = (f"{math.ceil(needed / KV_HEADROOM)}{'' if complete else '+'}"
                 if needed else "—")
        flag = "  SHORT" if needed and buys is not None and buys < needed else ""
        print(f"{spec['id']:<44} {declared or '—':>7} "
              f"{measured.get('weights_mib') or '—':>7} {measured.get('overhead_mib') or '—':>6} "
              f"{measured.get('kv_needed_mib') or '—':>7} "
              f"{(str(needed) + ('' if complete else '+')) if needed else '—':>6} "
              f"{buys or '—':>6} {least:>11}  "
              f"{measured.get('measured_at')} {measured.get('host')} "
              f"{measured.get('source') or ''}{flag}")
    print(f"""
needs = weights + overhead + the KV cache vLLM said one max_model_len request needs;
a '+' means no launch of that model ever failed and said it, so the figure is a
floor. buys = vram_mb x {KV_HEADROOM} (KV_HEADROOM). min vram_mb = needs / {KV_HEADROOM}.""")


def check(models: list[dict]) -> int:
    """Fail when ``vram_mb x KV_HEADROOM`` no longer buys a measured launch.

    That is the property the number exists for. Until 12.12.2026 this compared
    ``vram_mb`` with the weights and failed on a difference either way; the
    journal showed that a ``vram_mb`` equal to the weights is precisely what
    would break the Qwen3-VL launches (see the module note), so a larger number
    is not drift but the margin that keeps them alive.

    Deliberately silent about unmeasured entries, and about measured ones whose
    overhead is unknown: failing on those would mean a gate that is red for a
    reason no commit can fix, and a gate like that stops being read — which is how
    the blanket "rough estimates" comment survived a year.
    """
    problems: list[str] = []
    judged = 0
    for spec in models:
        measured = spec.get("vram_measured")
        if not measured:
            continue
        needed, complete = _needed(measured)
        if needed is None:
            continue
        judged += 1
        declared = spec.get("vram_mb") or 0
        buys = int(declared * KV_HEADROOM)
        if buys < needed:
            problems.append(
                f"  {spec['id']}: vram_mb {declared} x {KV_HEADROOM} buys {buys} MiB, "
                f"a launch needs{'' if complete else ' at least'} {needed} "
                f"({needed - buys} short) — vram_mb must be at least "
                f"{math.ceil(needed / KV_HEADROOM)}")

    if problems:
        print("vram_mb no longer buys what a measured launch needs:")
        print("\n".join(problems))
        print("\nRaise vram_mb, or re-measure (`python scripts/measure_vram.py "
              "--from-journal --write` on the serving box) if the model changed.")
        return 1
    print(f"{judged} measured entr{'y' if judged == 1 else 'ies'} judged, every vram_mb "
          f"x {KV_HEADROOM} covers what its launch needs "
          f"({len(models) - judged} not judged: unmeasured or overhead unknown)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="one registry id")
    parser.add_argument("--all", action="store_true",
                        help="every vllm entry, one after another")
    parser.add_argument("--write", action="store_true",
                        help="patch config/models.yaml with the result")
    parser.add_argument("--from-journal", action="store_true",
                        help="every registered vLLM model the gateway journal has "
                             "launched; loads nothing")
    parser.add_argument("--report", action="store_true",
                        help="what is measured so far; reads nothing live")
    parser.add_argument("--check", action="store_true",
                        help="CI gate: measured entries still match their vram_mb")
    parser.add_argument("--gateway", default=None,
                        help="default: http://127.0.0.1:<Settings.port>, i.e. :8200")
    parser.add_argument("--api-key", default=None,
                        help="default: ATR_API_KEY, as the gateway itself reads it")
    parser.add_argument("--gpu", type=int, default=None,
                        help="card index to record when /gpu does not name one")
    args = parser.parse_args()

    models = load_registry()
    default_gateway, default_key = gateway_defaults()
    gateway = args.gateway or default_gateway
    api_key = args.api_key or default_key
    if args.check:
        return check(models)
    if args.report:
        report(models)
        return 0

    if args.from_journal:
        results = from_journal(models)
        for model_id, result in results.items():
            needed, complete = _needed(result)
            print(f"{model_id}: weights {result['weights_mib']}, overhead "
                  f"{result['overhead_mib']}, KV need {result['kv_needed_mib']} -> "
                  f"needs {'' if complete else '>= '}{needed} MiB "
                  f"({result['launches']} launches)")
        if args.write:
            text = REGISTRY.read_text(encoding="utf-8")
            for model_id, result in results.items():
                text = write_measurement(text, model_id, result)
            REGISTRY.write_text(text, encoding="utf-8")
            print(f"written into {REGISTRY.name}")
        else:
            print("\nNothing written. Re-run with --write to put these in the registry.")
        return 0

    if args.all:
        targets = [m["id"] for m in models if m.get("engine") == "vllm"]
    elif args.model:
        targets = [args.model]
    else:
        parser.error("pass --from-journal, --model, --all, --report or --check")
        return 2

    results = {}
    for model_id in targets:
        print(f"{model_id}:")
        result = measure(model_id, gateway, api_key, args.gpu)
        pids = result.pop("_pids")
        results[model_id] = result
        print(f"  resident total {result['total_mib']} MiB across pids {pids}")
        if result["weights_mib"]:
            print(f"  weights {result['weights_mib']} MiB, "
                  f"KV cache {result['kv_cache_mib']} MiB")

        if args.write:
            text = REGISTRY.read_text(encoding="utf-8")
            REGISTRY.write_text(
                write_measurement(text, model_id, result), encoding="utf-8")
            print(f"  written into {REGISTRY.name}")

    if not args.write:
        print("\n" + json.dumps(results, indent=2))
        print("\nNothing written. Re-run with --write to put these in the registry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
