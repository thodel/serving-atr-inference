"""``merge_loras.py --only ID --adapter DIR``: the adapter named on the command line (#182).

On 12.12.2026 a model trained on UBELIX was measured on asteraix by editing
``config/models.yaml`` there: its entry named a hub repo that did not exist yet,
and the second model had no entry at all.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from atr_serving.registry import ModelSpec
from scripts import merge_loras
from scripts.merge_loras import adapter_of, spec_for_adapter

REGISTERED = ModelSpec(id="mixed-v1", engine="vllm", hf_repo="dh-unibe/mixed-v1",
                       base_model="Qwen/Qwen3.5-4B", vllm_venv="vllm-next", level="block",
                       lines_per_crop=6)


def _adapter(root: Path, **files: dict) -> Path:
    d = root / "trained-ubelix" / "m"
    d.mkdir(parents=True)
    for name, content in files.items():
        (d / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    return d


def test_a_registered_model_keeps_its_entry_and_takes_the_named_adapter(tmp_path):
    d = _adapter(tmp_path, adapter_config={"base_model_name_or_path": "other/base"})
    spec = spec_for_adapter("mixed-v1", d, [REGISTERED])
    assert adapter_of(spec) == str(d) and adapter_of(REGISTERED) == "dh-unibe/mixed-v1"
    assert (spec.base_model, spec.lines_per_crop) == ("Qwen/Qwen3.5-4B", 6)


def test_an_unregistered_model_is_described_by_its_adapter(tmp_path):
    """metadata.json first: peft may have written the snapshot path of another box."""
    d = _adapter(tmp_path, metadata={"base_model": "Qwen/Qwen3.5-4B"},
                 adapter_config={"base_model_name_or_path": "/scratch/hub/snapshots/abc"})
    spec = spec_for_adapter("line-v2", d, [REGISTERED])
    assert (spec.id, spec.base_model, adapter_of(spec)) == ("line-v2", "Qwen/Qwen3.5-4B", str(d))
    (d / "metadata.json").unlink()
    assert spec_for_adapter("line-v2", d, []).base_model == "/scratch/hub/snapshots/abc"


def test_an_adapter_that_names_no_base_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="does not name its base model"):
        spec_for_adapter("line-v2", _adapter(tmp_path, adapter_config={}), [])


def test_an_adapter_belongs_to_one_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["merge_loras.py", "--adapter", str(tmp_path)])
    with pytest.raises(SystemExit):
        merge_loras.main()
    assert "--adapter needs --only" in capsys.readouterr().err
