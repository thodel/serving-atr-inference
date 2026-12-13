# idhefix — environment & derived decisions

> **This file describes idhefix** (130.92.59.240, `hostname` `srv`), the serving box.
> Until 16.09.2026 it was named `asteraix-environment.md` and called the box
> "asterAIx" throughout; #136 corrected the name everywhere, including the text
> below. The name asteraix belongs to the training box, 130.92.59.242. The probe
> below is from June 2026. The current state of both machines is in
> [`INFRASTRUCTURE.md`](INFRASTRUCTURE.md). Where the two files differ (linger, disk,
> what runs on the cards), trust `INFRASTRUCTURE.md`: it was measured on 16.09.2026.

Captured from `scripts/probe_host.sh` on **2026-06-26**. This is the authoritative
description of the target host; engine pins and deploy choices derive from it.
Re-run the probe and update this file if the box changes.

## Facts

| Area | Value |
|---|---|
| Host / user | `srv` / `tobias` (no passwordless sudo) |
| IP | `130.92.59.240` (Uni Bern public range — firewall + API key matter) |
| OS | **Ubuntu 24.04.3 LTS** (noble), kernel 6.8 |
| CPU / RAM | Threadripper PRO 5965WX, 48 threads / **251 GB** |
| Disk | single `/` partition, 1.8 T — **100 % FULL, 0 B free (2026-08-06)**; was 80 % used / ~356 G free at the June probe |
| GPUs | **2× NVIDIA A40, 46068 MiB (~45 GB) each**, compute **8.6** (bf16 OK) |
| Driver / CUDA | **565.57.01 / CUDA 12.7** capability; toolkits 12.1/12.4/12.6 installed, `nvcc` 12.6 |
| **GPU 0** | **shared** — ~10 GB used by an existing `rag-change/venv` service |
| **GPU 1** | **free** (4 MiB) |
| Python | **3.12.3 only** (`/usr/bin/python3`); no 3.11; `venv` available; pip 24.0 |
| Package mgrs | no conda, no Lmod modules, **no Slurm** (plain box) |
| Containers | docker 28.5 present but **socket denied** (user not in `docker` group); **rootless podman 4.9.3** works; NVIDIA Container Toolkit 1.18 installed |
| systemd | v255; **Linger=no**; user cannot `sudo -n`; can use `systemctl --user` |
| Ports in use | `:8000`(local), `:8080`, `:9000`, `:11434`(Ollama), `:80`(nginx), `:22` |
| Existing svcs | docker, nginx, Ollama (`:11434`), a RAG service on GPU 0 |
| Dev tools | git 2.43, gcc/g++ 13.3, make 4.3 (gh NOT installed on the box) |

## Derived decisions

1. **Python 3.12 everywhere.** All engine venvs use the system `python3.12`. Risk: if
   `kraken` or `party` reject 3.12, install `python3.11` via deadsnakes (needs admin) —
   only then. vLLM, TrOCR/transformers are fine on 3.12.
2. **No system CUDA toolkit dependency.** Driver 565 / CUDA 12.7 covers any cu12x wheel.
   Each venv brings its own `torch` (cu12x wheel). Don't link against `/usr/local/cuda`.
3. **GPU placement: default everything to GPU 1.** GPU 0 is shared with a live RAG
   workload — keep our footprint off it. GPU 1 (45 GB) hosts pinned small engines
   (LightOnOCR + TrOCR + kraken ≈ 10–11 GB; party is lazy since #298 and holds
   ≈ 14.6 GB while it runs) plus **one** resident 8 B Qwen3-VL
   (≈ 18 GB + KV cache). A second concurrent 8 B only fits by overflowing to GPU 0 — the
   ModelManager must read **live free VRAM via `nvidia-smi`** (not a static budget) and
   use GPU 0 only when it has room. → affects ISSUE #6.
4. **Process supervision without root.** No passwordless sudo and `Linger=no` mean we
   cannot rely on root `systemctl` for the dynamic `atr-vllm@` units. Options, in order:
   - **(recommended) ModelManager spawns vLLM as child subprocesses** (`subprocess.Popen`,
     track PID, health-check the port, `terminate()` on evict). No sudo, no linger.
     → replaces the `atr-vllm@.service` approach in ISSUE #5/#6.
   - Gateway + pinned engines run as **`systemctl --user`** units (request a one-time
     admin `loginctl enable-linger tobias` so they survive logout), or under
     tmux/`nohup` as a fallback.
   - **rootless podman** (quadlet user units) if containerization is preferred later.
5. **Ports.** `:8000` is taken. Use **gateway `:8200`**, engines `:8201` (kraken),
   `:8202` (trocr), `:8203` (party), vLLM instances `:8210+`. All engines bind
   `127.0.0.1`; only the gateway is reachable off-host.
6. **Exposure / firewall.** The box has a routable IP. Bind the gateway to the host and
   add a `ufw` allow rule **scoped to the agentic_historian VM source IP** for `:8200`
   (needs admin once), or reverse-proxy via the existing nginx. API key is mandatory
   regardless. → ISSUE #9; confirm the VM's IP and `ufw status` (needs sudo).
7. **HF cache / disk.** Set `HF_HOME` explicitly (e.g. `/home/tobias/atr-cache/hf`) and
   monitor — `/` is a single partition shared with everything else on the box.

   **Update 2026-08-06: `/` reached 100 % full (0 B free)**, which broke a pip install
   and puts every running service at risk. Our own footprint at that point was ~78 GB:
   `~/.cache/pip` 17 G (pure cache, safe to purge), `~/atr-cache/hf` 26 G (bases),
   `~/atr-cache/vllm-merged` 35 G (what vLLM actually serves). The remaining ~1.6 TB
   belongs to the box's other tenants (RAG service, Ollama, docker) — check with
   `sudo du -xh --max-depth=2 / | sort -h | tail -20` before deleting anything of ours.

   Consequence for training: the trainer's disk guard (`ATR_TRAIN_MIN_FREE_DISK_GB`,
   default 50) refuses to start a job on a box this full — correctly. A small job like
   the Thun test case needs well under 1 GB of materialized pages, so lower the guard
   explicitly for it rather than pretending the headroom exists.
8. **Coexistence.** Ollama (`:11434`), nginx (`:80`), docker and the RAG service are
   already running. Our stack must not grab their ports or GPU 0 memory.

## Engine install results (spike, 2026-06-29 — all PASS on Python 3.12)

| stack | result |
|---|---|
| kraken | 7.0.2 — OK |
| trocr | transformers 5.12.1, torch 2.6.0+cu124 — OK |
| party | kraken-based (`party_svc` uses `kraken.rpred`); covered by the kraken install |
| vllm | **0.23.0** — OK, but see the torch/CUDA pin below |

**vLLM pin (important).** Current vLLM (0.2x, e.g. 0.23.0) ships a **CUDA-13 build**
of the compiled `vllm._C` extension — it needs `libcudart.so.13` and fails on this
driver (`ImportError: libcudart.so.13`); driver 565 tops out at CUDA 12.7 and would
need ≥580 for CUDA 13. Fixing *torch* to cu128 isn't enough — vLLM's own native code
is the problem. **vLLM 0.11.0** is the last **CUDA-12.8** build that still supports
Qwen3-VL (Qwen3-VL requires vLLM ≥ 0.11.0). Verified on the box: `vllm 0.11.0`,
`torch 2.8.0+cu128`, `vllm._C` imports, `cuda.is_available() == True`. So
`make_venvs.sh` installs `torch==2.8.0` from the **cu128** index *before*
`vllm==0.11.0`. Chosen over the driver upgrade (≥580, reboot + RAG downtime) and
cuda-compat (fiddly). **Caveat:** LightOnOCR-2 (Jan 2026) may be too new for vLLM
0.11.0 — revisit (driver upgrade / cuda-compat) if that model is required.

**A second vLLM, since 2026-09-21 (#157).** The paragraph above is right about the
*default* wheel and wrong as a general statement: vLLM also publishes **cu129** builds
(`https://wheels.vllm.ai/<version>/cu129`), and those run on driver 565 through CUDA 12
minor-version compatibility. Measured on this box with vLLM 0.29.0+cu129 and
torch 2.13.0+cu129: `cuda.is_available()`, a matmul on GPU 1, `vllm._custom_ops`
imports, `Qwen3_5ForConditionalGeneration` listed; the same vLLM from PyPI (cu130)
stops with "The NVIDIA driver on your system is too old (found version 12070)".
It lives in **`.venvs/vllm-next`** (`bash scripts/make_venvs.sh vllm-next`, pins in
`engines/vllm-next/requirements.txt`), beside — not instead of — `.venvs/vllm`. A
model opts in with `vllm_venv: vllm-next` in `config/models.yaml`; today only
`qwen3.5-4b-german-xix-v2` does, and a test pins that. Moving a proven model to the
newer vLLM is a decision to take with a measurement, not a side effect of a build.
So neither the driver upgrade nor cuda-compat is needed for a model newer than 0.11
supports; check for a cu12x wheel first.

## Swap: full is not the same as busy (#213)

Measured 11.10.2026: 92 % of the 10 GiB swap partition taken, `vmstat` si/so at
0, `/proc/pressure/memory` at 0.00 — the swap had filled over 32 weeks and was
never touched again. Two thirds of it belonged to two processes that did
nothing: a `train.py prepare` from the 10th of June (6 GiB swapped, 14 MiB
resident, a 7.4 GiB `.arrow` on the research share still open for writing, in a
tmux whose socket was dead) and a vLLM from the February boot (owned by root, no
unit, still answering on `127.0.0.1:8000`). The live `gunicorn` workers of the
neighbours' RAG service hold the rest and are not ours to touch.

Why it counts without an OOM in sight: the swap is the reserve for the moment a
run has to push cold pages out. With 830 MiB left, that moment is not swapping
but harder reclaim, and in a unit with `MemoryHigh` that is throttling — the
mechanism behind ch-h-bot#467.

Read it, repeatably and without touching anything:

```bash
python3 scripts/swap_holders.py            # swap in use, pressure, every holder largest first
sudo python3 scripts/swap_holders.py       # also other users' open files on the share
```

Per holder: swapped and resident MiB, state, user, age, command, and the files
open under `/mnt/wbkolleg_dh_1`. A process swapped out almost entirely and
asleep for months is one somebody decides about; the script never signals.
### The rule, on a timer

The June run was found by accident, four months late. `--rule` finds the next
one within two weeks:

| a holder is | when |
|---|---|
| a **candidate** | swapped >= 256 MiB with resident <= 5 % of that, not running, older than 14 days |
| **stale** | a candidate that used at most 0.1 % of one core (~86 CPU s a day) over at least 7 days |

Not "no CPU time at all": that was the first form of the rule, and on 25.10. it
dropped the boot vLLM (pid 2274) without a word — it answers on `:8000`, its
event loop ticks, so its CPU time is never unchanged, although it serves nobody.
A candidate above the rate is listed as *alive*, with its rate, never left out.

The rate needs two readings, so `--rule` keeps per process (pid and start time)
its CPU ticks at the first reading and now in
`~/.local/state/atr/swap_holders.json`. On a first reading, or with that file
unreadable, a holder is a candidate and never stale. A file on the
share that a holder keeps open for writing and that has not changed for 14 days
is named beside it. The 11.10. reading under this rule: the June run and the boot
vLLM are stale, and the `change` gunicorn workers are not candidates (8 GiB
resident each, running).

`atr-swap-check.timer` runs it weekly (Monday 07:13, `Persistent=true`), installed
and enabled by `scripts/install_user_units.sh`. A stale holder makes the unit exit
1, so it shows in `systemctl --user --failed` with the finding in
`journalctl --user -u atr-swap-check`. The rule never ends a process. Ending one
is decided per pid, as in #213: for a training run, first decide on its output on
the share, then `kill <pid>`; for someone else's or root's process, first find who
started it and what points to it. Like every user unit here, the timer only runs
while linger is on.

Whether 10 GiB of swap at `swappiness=60` is the right shape for a 251 GiB box
that keeps models resident is the open question of #213 — lowering swappiness
(`vm.swappiness=10`) keeps cold pages of resident models in RAM longer, at the
price of less file cache; nothing here changes it.

## Open confirmations (need admin / info)
- Two-server topology: **idhefix** (`srv`, `130.92.59.240`) runs this stack; the
  client is **agentic_historian on `tei.dh.unibe.ch`**. Confirm `ufw status` and the
  source IP `tei.dh.unibe.ch` actually uses to reach `:8200`.
- Whether a one-time `loginctl enable-linger tobias` (or adding `tobias` to `docker`)
  is acceptable — decides supervision style.
- Whether kraken/party install cleanly on Python 3.12.
