"""Compare selected-window loading and measure a first view and a window change."""

from __future__ import annotations

import gc
import json
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from eeg_agent.preview import _WindowArray, signal_preview
from eeg_agent.reproducibility import sha256_file
from eeg_agent.tools import EEGTools
from eeg_visualization import read_npz


def measure(fn):
    gc.collect()
    tracemalloc.start()
    try:
        start = time.perf_counter()
        result = fn()
        duration = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        return result, {"ms": round(duration * 1000, 1), "peak_tracemalloc_MiB": round(peak / 2**20, 2)}
    finally:
        tracemalloc.stop()


def run(root: Path):
    tools = EEGTools(root, root / "out")
    source = root / "synthetic.npz"
    shape = (1000, 32, 1000)
    # Nontrivial compression cost. No external samples or real identifiers.
    rng = np.random.default_rng(2026)
    np.savez_compressed(
        source, data=rng.standard_normal(shape, dtype=np.float32), sfreq=250.0, data_unit="uV"
    )
    before = sha256_file(source)
    result = {
        "shape": shape,
        "uncompressed_MiB": np.prod(shape).item() * 4 / 2**20,
        "file_MiB": round(source.stat().st_size / 2**20, 2),
    }
    old, result["full_load"] = measure(lambda: read_npz(source, max_windows=32))
    new, result["streamed_load"] = measure(
        lambda: read_npz(source, max_windows=32, window_reader=_WindowArray)
    )
    np.testing.assert_array_equal(old.data, new.data)
    np.testing.assert_array_equal(old.indices, new.indices)
    for label, window in (("first_preview", 0), ("change_window", 763)):
        view, result[label] = measure(
            lambda window=window: signal_preview(tools, source, window=window)
        )
        assert view["window"] == window and len(view["traces"]) == 8
        if window == 0:
            np.testing.assert_array_equal(view["traces"], old.data[0, :8])
    assert before == sha256_file(source)
    return {**result, "matching_samples": True, "sha256_unchanged": True}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="eeg-preview-") as tmp:
        print(json.dumps(run(Path(tmp)), indent=2))
