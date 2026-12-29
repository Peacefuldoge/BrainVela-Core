"""Compatibility checks across the workbench and versioned Agent execution."""
import json
from pathlib import Path

import numpy as np
import pytest

from eeg_agent import EEGTools
from eeg_agent.plan_versions import activate_plan
from eeg_agent.transforms import transform_info


def test_bad_dependency_is_not_silently_removed():
    step = {"id": "E1", "tool": "inspect_eeg", "args": {"source": "$input"}, "depends_on": ["E9"]}
    with pytest.raises(ValueError, match="dependencies"):
        activate_plan({}, [step])


def test_signal_unit_overrides_are_consistent(tmp_path):
    tools = EEGTools(tmp_path, tmp_path / "out")
    source = tmp_path / "signal.npz"
    np.savez(source, data=np.ones((1, 512)), sfreq=256, channel_names=["F3"], data_unit="mV")
    for name in ("inspect_eeg", "assess_eeg_quality", "preprocess_eeg", "transform_eeg"):
        with pytest.raises(ValueError, match="conflicts"):
            tools.invoke(name, {"source": str(source), "input_unit": "V"})
    assert transform_info(tools, source, input_unit="mV")["source_unit"] == "mV"


def test_mixed_batch_keeps_unreadable_input_once(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    tools = EEGTools(root, tmp_path / "out")
    bad = root / "broken.npz"
    bad.write_bytes(b"not a zip archive")
    np.savez(root / "flat.npz", data=np.zeros((1, 1500)), sfreq=250, channel_names=["F3"])
    args = {"source_dir": str(root), "preprocessing": {"use_ica": False}}
    result = tools.invoke("batch_preprocess", args)
    manifest = json.loads(Path(result["manifest_json"]).read_text(encoding="utf8"))
    assert result["requires_review"] == 2 and result["n_skipped"] == 0
    assert manifest["files"][str(bad)]["qc"]["status"] == "unavailable"
    assert manifest["skipped"] == []
    assert not any("output_npz" in row for row in manifest["files"].values())
