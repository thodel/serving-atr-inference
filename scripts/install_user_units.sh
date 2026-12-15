#!/usr/bin/env bash
# Install the ATR systemd USER units (no root needed) and enable them;
# lazy engines (party, #298) are installed only, the gateway starts them.
#
# idhefix has no passwordless sudo and Linger=no, so we run everything as
# `systemctl --user`. Survival across logout needs linger, which is the ONE
# step that needs an admin (run once):   sudo loginctl enable-linger "$USER"
#
# Usage:  bash scripts/install_user_units.sh [--no-start]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_SRC="${ROOT}/deploy/systemd"
UNIT_DST="${HOME}/.config/systemd/user"
START=1
[ "${1:-}" = "--no-start" ] && START=0

# Engines + gateway. vLLM is NOT a unit — the ModelManager spawns it as a
# subprocess (see docs/idhefix-environment.md / IMPLEMENTATION_PLAN.md §8).
#
# atr-train is NOT here any more. Training moved to asteraix on 16.09.2026
# (training-atr-models, #137/#139). The in-repo trainer has none of that
# repo's job-ownership rules (training-atr-models#15): started again on this box
# against the shared job store, it would mark asteraix's live runs failed on its
# first tick (their pids are not alive here), start asteraix's queued jobs on
# this card, and its startup cleanup would delete registrations in progress on
# the shared trained/. A routine re-run of this script used to do exactly that.
UNITS=(atr-kraken atr-trocr atr-party atr-gateway)
# Lazy engines (#298): installed, but neither enabled nor started here. The
# gateway starts them with their next call and stops them after idle; a unit
# enabled for default.target, or started by this script, would put party's
# 14.6 GB back on card 1 at every deploy and every boot. On 15.12.2026 a
# routine run of this script started party next to a resident 9B Qwen; the
# gateway stopped it 22 s later. Must match the engines with
# `residency: lazy` in config/models.yaml (tests/test_298_lazy_install.py).
LAZY=(atr-party)
RETIRED=(atr-train)
# Read-only checks that run on a timer, not as services (#213).
TIMERS=(atr-swap-check)

mkdir -p "${UNIT_DST}"
for u in "${UNITS[@]}"; do
  cp "${UNIT_SRC}/${u}.service" "${UNIT_DST}/${u}.service"
  echo "installed ${u}.service"
done
for t in "${TIMERS[@]}"; do
  cp "${UNIT_SRC}/${t}.service" "${UNIT_DST}/${t}.service"
  cp "${UNIT_SRC}/${t}.timer" "${UNIT_DST}/${t}.timer"
  echo "installed ${t}.timer"
done

systemctl --user daemon-reload

# Say so, loudly, if a retired unit is still enabled or running here. Not
# disabled automatically: that is an operator's decision on a live box.
for u in "${RETIRED[@]}"; do
  if systemctl --user is-enabled "${u}.service" >/dev/null 2>&1 \
     || systemctl --user is-active "${u}.service" >/dev/null 2>&1; then
    echo "WARNING: ${u}.service is retired (training runs on asteraix) but is still"
    echo "         enabled or running here. Stop it:  systemctl --user disable --now ${u}.service"
  fi
done

if ! loginctl show-user "$USER" 2>/dev/null | grep -q 'Linger=yes'; then
  echo "WARNING: linger is OFF — user services stop on logout."
  echo "         Ask an admin to run once:  sudo loginctl enable-linger $USER"
fi

is_lazy() { local l; for l in "${LAZY[@]}"; do [ "$l" = "$1" ] && return 0; done; return 1; }

for u in "${UNITS[@]}"; do
  if is_lazy "$u"; then
    # Enabled by an earlier run of this script: take it out of default.target.
    # Not stopped: if it runs, a caller may be reading with it, and the
    # gateway stops it once it is idle.
    if systemctl --user is-enabled "${u}.service" >/dev/null 2>&1; then
      systemctl --user disable "${u}.service"
      echo "disabled ${u}.service — lazy (#298): the gateway starts it on demand"
    fi
    continue
  fi
  systemctl --user enable "${u}.service"
done
for t in "${TIMERS[@]}"; do
  systemctl --user enable --now "${t}.timer"
done

if [ "${START}" -eq 1 ]; then
  # Start engines first, gateway last; lazy engines not at all.
  for u in "${UNITS[@]}"; do
    is_lazy "$u" && continue
    systemctl --user start "${u}.service" || echo "  (start failed: ${u} — check the venv exists)"
  done
fi

echo
echo "Status:"
systemctl --user --no-pager --plain list-units 'atr-*' || true
systemctl --user --no-pager list-timers 'atr-*' || true
echo
echo "Logs:   journalctl --user -u atr-gateway -f"
echo "Health: curl -s localhost:8200/health"
