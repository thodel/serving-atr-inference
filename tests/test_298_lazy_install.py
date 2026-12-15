"""#298: the installer leaves a lazy engine to the gateway.

On 15.12.2026 a routine run of ``scripts/install_user_units.sh`` started party
next to a resident 9B Qwen on card 1; the gateway stopped it 22 s later. The
unit was also enabled for ``default.target``, so every boot of idhefix put its
14.6 GB back on the card. These tests run the real script against a fake
``systemctl`` and a throwaway home, as tests/test_retired_trainer_unit.py does.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

from atr_serving.config import Settings
from atr_serving.registry import load_registry

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "install_user_units.sh"


def _run(tmp_path: Path, party_enabled: bool) -> tuple[subprocess.CompletedProcess, str]:
    bin_dir, home, log = tmp_path / "bin", tmp_path / "home", tmp_path / "calls.log"
    bin_dir.mkdir()
    home.mkdir()
    enabled = "0" if party_enabled else "1"
    (bin_dir / "systemctl").write_text(f"""#!/usr/bin/env bash
echo "systemctl $*" >> "{log}"
case "$*" in
  *"is-enabled atr-party.service"*) exit {enabled} ;;
  *"is-enabled atr-train.service"*|*"is-active atr-train.service"*) exit 1 ;;
esac
exit 0
""")
    (bin_dir / "loginctl").write_text('#!/usr/bin/env bash\necho "Linger=yes"\n')
    for f in bin_dir.iterdir():
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    env = {"PATH": f"{bin_dir}{os.pathsep}/usr/bin:/bin", "HOME": str(home), "USER": "tester"}
    result = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True,
                            text=True, timeout=30)
    return result, log.read_text()


def test_party_is_installed_but_neither_enabled_nor_started(tmp_path):
    result, log = _run(tmp_path, party_enabled=False)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "home/.config/systemd/user/atr-party.service").is_file()
    assert "enable atr-party" not in log
    assert "start atr-party" not in log
    assert "disable atr-party" not in log
    for u in ("atr-kraken", "atr-trocr", "atr-gateway"):
        assert f"enable {u}.service" in log and f"start {u}.service" in log


def test_a_party_enabled_by_an_earlier_run_is_disabled_not_stopped(tmp_path):
    result, log = _run(tmp_path, party_enabled=True)
    assert result.returncode == 0, result.stderr
    assert "systemctl --user disable atr-party.service" in log
    party_calls = [line for line in log.splitlines() if "atr-party" in line]
    assert not [c for c in party_calls if " stop " in f" {c} " or "--now" in c], party_calls
    assert "lazy (#298)" in result.stdout


def test_the_gateway_still_starts_last(tmp_path):
    _, log = _run(tmp_path, party_enabled=False)
    starts = [line.split()[-1] for line in log.splitlines() if " start " in f" {line} "]
    assert starts[-1] == "atr-gateway.service"


def test_the_installers_lazy_list_is_the_registrys():
    script = SCRIPT.read_text()
    listed = set(re.search(r"^LAZY=\((.*?)\)", script, re.M).group(1).split())
    registry = load_registry(Settings().models_config)
    lazy = {f"atr-{name}" for name in Settings().engine_urls()
            if (spec := registry.get(name)) is not None
            and spec.engine == name and spec.residency == "lazy"}
    assert listed == lazy
