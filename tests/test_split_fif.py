"""Exercise actual MNE split-file references, including the last part."""

from pathlib import Path

import mne
import numpy as np
import pytest

from eeg_agent import EEGTools
from eeg_agent.batch import preview_batch
from eeg_agent.reproducibility import sha256_file, source_paths


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    root = tmp_path_factory.mktemp("fif")
    data = root / "data"
    data.mkdir()
    info = mne.create_info(["F3", "F4", "C3", "C4"], 1000, "eeg")
    samples = np.random.default_rng(4).normal(0, 1e-6, (4, 170_000))
    raw = mne.io.RawArray(samples, info, verbose=False)
    parts = raw.save(
        data / "demo_raw.fif",
        split_size="2MB",
        buffer_size_sec=1.0,
        split_naming="neuromag",
        verbose=False,
    )
    assert len(parts) == 3

    # A nonzero first sample alone does not imply a split recording.
    standalone = data / "standalone_raw.fif"
    raw.crop(tmin=130).save(standalone, verbose=False)
    before = {p: sha256_file(p) for p in [*parts, standalone]}
    yield EEGTools(data, root / "out"), parts, standalone
    assert {p: sha256_file(p) for p in before} == before


@pytest.mark.parametrize("index", [0, 1, 2], ids=["first", "middle", "last"])
def test_split_part_cannot_be_used_as_a_single_recording(recordings, index):
    tools, parts, _ = recordings
    # The last part points only backwards and raw.filenames lists only itself.
    with pytest.raises(ValueError, match="split FIF"):
        source_paths(parts[index], data_root=tools.data_root)
    with pytest.raises(ValueError, match="split FIF"):
        tools._resolve(parts[index])


def test_batch_skips_every_split_part_and_keeps_standalone_fif(recordings):
    tools, parts, standalone = recordings
    plan = preview_batch(tools, source_dir=str(tools.data_root), preprocessing={"use_ica": False})
    assert [Path(row["source"]) for row in plan["files"]] == [standalone]
    assert {Path(row["source"]) for row in plan["skipped"]} == set(parts)
    assert all("split FIF" in row["reason"] for row in plan["skipped"])
