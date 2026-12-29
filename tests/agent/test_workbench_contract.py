"""Workbench contracts that also apply to headless tools and Agent runs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from eeg_agent import EEGSession, EEGTools
from eeg_agent.science import review_preprocessing


@pytest.fixture
def roots(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    return EEGTools(data, tmp_path / "out")


def recording():
    t = np.arange(2500) / 250
    return np.array([6 * np.sin(2 * np.pi * hz * t) for hz in [7, 9, 11, 13]])


@pytest.mark.parametrize("cache", [True, False])
def test_uploaded_numeric_recording_can_be_processed_without_mutating_it(roots, cache):
    source = roots.output_root / "uploads" / "one" / "example.npz"
    source.parent.mkdir(parents=True)
    np.savez(
        source,
        data=recording() * 1e-6,
        data_unit="V",
        sfreq=250,
        channel_names=["F3", "F4", "C3", "C4"],
    )
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    args = {"source": str(source), "use_ica": False, "use_cache": cache}
    result = roots.invoke("preprocess_eeg", args)
    assert result["window_seconds"] == 2 and result["shape"][1:] == [4, 500]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert json.loads(Path(result["provenance_json"]).read_text())["source_sha256"] == before
    if cache:
        assert roots.invoke("preprocess_eeg", args)["cache_hit"]


def test_reject_companion_outside_upload_folder_before_opening_raw(roots):
    source = roots.output_root / "uploads" / "one" / "header.vhdr"
    source.parent.mkdir(parents=True)
    (source.parent.parent / "other.eeg").write_bytes(b"example")
    source.write_text("DataFile=../other.eeg\n")
    with pytest.raises(ValueError, match="companion"):
        roots.invoke("inspect_eeg", {"source": str(source)})


def test_numeric_input_metadata_is_consistent_for_qc_suggestions_and_validation(roots):
    source = roots.data_root / "signals.npy"
    np.save(source, recording() * 1e-6)
    args = {
        "source": str(source),
        "input_sfreq": 250,
        "input_channels": ["F3", "F4", "C3", "C4"],
        "mat_unit": "V",
    }
    qc = roots.invoke("assess_eeg_quality", args)
    assert not qc["flagged_channels"] and qc["channels"][0]["name"] == "F3"
    assert roots.invoke("validate_eeg", args)["status"] == "pass"
    proposal = roots.invoke("propose_preprocessing", args)["proposal"]
    assert proposal["mat_unit"] == "V" and proposal["input_sfreq"] == 250
    assert proposal["input_channels"] == args["input_channels"]


def test_default_science_review_matches_default_two_second_window():
    assert review_preprocessing({}) == review_preprocessing({"window_seconds": 2.0})


def test_set_companion_is_resolved_from_header_and_confined(roots):
    from scipy.io import savemat

    from eeg_agent.reproducibility import source_paths

    source = roots.data_root / "example.set"
    chosen = roots.data_root / "renamed.fdt"
    chosen.write_bytes(b"data")
    savemat(source, {"EEG": {"data": "renamed.fdt", "nbchan": 4, "pnts": 20}})
    assert source_paths(source, data_root=roots.data_root) == [source, chosen]
    (roots.output_root / "other.fdt").write_bytes(b"data")
    savemat(source, {"EEG": {"data": "../out/other.fdt"}})
    with pytest.raises(ValueError, match="companion"):
        roots.invoke("inspect_eeg", {"source": str(source)})


def test_utf8_companion_names_and_npz_units(roots):
    from eeg_agent.reproducibility import source_paths
    from eeg_universal import load_raw

    path = roots.data_root / "sample.vhdr"
    path.write_text("[Common Infos]\nCodepage=UTF-8\nDataFile=记录.eeg\n", encoding="utf-8")
    data = roots.data_root / "记录.eeg"
    data.write_bytes(b"test")
    assert source_paths(path, data_root=roots.data_root) == [path, data]
    numeric = roots.data_root / "known.npz"
    np.savez(numeric, data=recording() * 1e-6, data_unit="V", sfreq=250)
    with load_raw(numeric) as raw:
        np.testing.assert_allclose(raw.get_data(), recording() * 1e-6)


def test_agent_batch_approval_edits_cannot_swap_directories(roots):
    s = EEGSession(data_root=roots.data_root, output_root=roots.output_root)
    s.store.create_run(
        session_id=s.session_id,
        thread_id="t",
        task="process",
        input_file="x",
        strategy=s.strategy,
        model=s.model_name,
    )
    s.store.update_run(
        "t",
        status="awaiting_approval",
        pending=[{"tool": "batch_preprocess", "arguments": {"source_dir": str(roots.data_root)}}],
    )
    with pytest.raises(ValueError, match="source"):
        list(s.resume_run("t", parameters={"source_dir": str(roots.data_root / "other")}))


def test_late_output_and_double_resume_cannot_replace_newer_state(tmp_path):
    from eeg_agent.persistence import SessionStore
    from eeg_agent.session import EEGSession

    data = tmp_path / "data"
    data.mkdir()
    inputs = [data / (str(i) + ".npz") for i in range(3)]
    for p in inputs:
        p.write_bytes(b"file selection")
    s1 = EEGSession(data_root=data, output_root=tmp_path / "out")
    s1.set_file(inputs[0])
    s2 = EEGSession(data_root=data, output_root=s1.output_root, session_id=s1.session_id)
    s2.set_file(inputs[1])
    assert not s1.select_output(inputs[0], inputs[2])
    assert s1.current_file == str(inputs[1])
    assert s1.select_output(inputs[1], inputs[2])
    store = SessionStore(s1.output_root)
    assert store.get(s1.session_id)["current_file"] == str(inputs[2])
    store.create_run(
        session_id=s1.session_id,
        thread_id="one",
        task="test",
        input_file=str(inputs[1]),
        strategy=s1.strategy,
        model="test",
    )
    store.update_run("one", status="awaiting_approval", pending=[{"name": "a"}])
    run = store.get_run("one")
    store.claim_run(run)
    with pytest.raises(ValueError, match="changed"):
        store.claim_run(run)


def test_session_run_lock_recovers_after_an_abrupt_process_exit(tmp_path):
    import subprocess
    import sys

    from eeg_agent.persistence import SessionStore

    store = SessionStore(tmp_path)
    with store.run_lock("t"):
        assert store.run_is_active("t")
        with pytest.raises(ValueError, match="already running"), SessionStore(tmp_path).run_lock("t"):
            pytest.fail("another worker entered an active task")
    assert not store.run_is_active("t")
    child = """import os,sys
from eeg_agent.persistence import SessionStore
with SessionStore(sys.argv[1]).run_lock("t"):
    os._exit(22)
"""
    assert (
        subprocess.run(
            [sys.executable, "-B", "-c", child, str(tmp_path)], timeout=30, check=False
        ).returncode
        == 22
    )
    with store.run_lock("t"):
        assert store.run_is_active("t")


def test_cache_and_batch_locks_recover_after_abrupt_exit(tmp_path):
    import subprocess
    import sys

    from eeg_agent.reproducibility import operation_lock

    path = tmp_path / "operation.lock"
    with operation_lock(path, timeout=0), pytest.raises(TimeoutError), operation_lock(path, timeout=0):
        pytest.fail("two writers entered the same operation")
    child = """import os,sys
from pathlib import Path
from eeg_agent.reproducibility import operation_lock
with operation_lock(Path(sys.argv[1]), timeout=0):
    os._exit(22)
"""
    assert (
        subprocess.run(
            [sys.executable, "-B", "-c", child, str(path)], timeout=30, check=False
        ).returncode
        == 22
    )
    with operation_lock(path, timeout=0):
        pass


@pytest.mark.parametrize("ndim,prefix", [(2, "EEG"), (3, "Ch")])
def test_generated_channel_names_agree_across_tools(roots, ndim, prefix):
    from eeg_agent.preview import inspect_numeric

    path = roots.data_root / "unlabelled.npz"
    np.savez(path, data=recording() if ndim == 2 else recording()[None], sfreq=250)
    args = {"source": str(path)}
    names = [prefix + str(i + 1) for i in range(4)]
    assert inspect_numeric(roots, path)["channels"] == names
    assert roots.invoke("inspect_eeg", args)["channels"] == names
    assert [row["name"] for row in roots.invoke("assess_eeg_quality", args)["channels"]] == names
    report = roots.invoke("validate_eeg", args)
    assert report["channels"] == names and report["channels_assumed"]


def test_transposed_recording_validates_channels_on_the_correct_axis(roots):
    path = roots.data_root / "transposed.npz"
    np.savez(path, data=recording().T, sfreq=250, channel_names=["Fz", "Cz", "Pz", "Oz"])
    args = {"source": str(path)}
    report = roots.invoke("validate_eeg", args)
    assert report["status"] == "pass" and report["shape"] == [2500, 4]
    assert report["channels"] == roots.invoke("inspect_eeg", args)["channels"]
    assert not report["channels_assumed"]


def test_processing_unlabelled_inputs_never_invents_cross_recording_matches(roots):
    from eeg_agent.preview import compare_recordings, inspect_numeric, signal_preview

    outputs = []
    for name in ["a", "b"]:
        path = roots.data_root / (name + ".npz")
        np.savez(path, data=recording(), sfreq=250)
        result = roots.invoke("preprocess_eeg", {"source": str(path), "use_ica": False})
        output = Path(result["output_npz"])
        assert inspect_numeric(roots, output)["channels_assumed"]
        assert signal_preview(roots, output)["channels_assumed"]
        outputs.append(output)
    assert not compare_recordings(roots, outputs)["common_channels"]
    explicit = roots.invoke(
        "preprocess_eeg",
        {"source": str(path), "use_ica": False, "input_channels": ["Cz", "Fz", "Pz", "Oz"]},
    )
    assert not inspect_numeric(roots, explicit["output_npz"])["channels_assumed"]


def test_single_file_cache_rejects_fif_split_sets(roots, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import mne

    from eeg_agent.reproducibility import source_paths

    file = roots.data_root / "sample_raw.fif"
    raw = mne.io.RawArray(recording() * 1e-6, mne.create_info(4, 250, "eeg"), verbose=False)
    raw.save(file, verbose=False)
    monkeypatch.setattr(
        mne.io,
        "read_raw_fif",
        lambda path, **opts: nullcontext(
            SimpleNamespace(filenames=(path, path.with_name("raw-1.fif")))
        ),
    )
    with pytest.raises(ValueError, match="split FIF"):
        source_paths(file, data_root=roots.data_root)
    with pytest.raises(ValueError, match="split FIF"):
        roots._resolve(file)


@pytest.mark.parametrize("flag", ["channels_assumed", "metadata_json"])
def test_channel_provenance_in_input_and_nested_metadata(roots, flag):
    from eeg_agent.preview import inspect_numeric

    data = recording()
    names = ["EEG1", "EEG2", "EEG3", "EEG4"]
    field = {flag: True if flag == "channels_assumed" else json.dumps({"channels_assumed": True})}
    raw = roots.data_root / "labels.npz"
    for array in (data[None], data):
        np.savez(raw, data=array, sfreq=250, channel_names=names, **field)
        assert inspect_numeric(roots, raw)["channels_assumed"]
        for tool in ("assess_eeg_quality", "validate_eeg", "inspect_eeg"):
            assert roots.invoke(tool, {"source": str(raw)})["channels_assumed"]
    for channels in (None, ["F3", "F4", "C3", "C4"]):
        result = roots.invoke(
            "preprocess_eeg", {"source": str(raw), "use_ica": False, "input_channels": channels}
        )
        assert inspect_numeric(roots, result["output_npz"])["channels_assumed"] is (channels is None)


@pytest.mark.parametrize("windowed", [True, False])
def test_inspect_npz_does_not_materialize_signals_just_to_check_shape(roots, monkeypatch, windowed):
    source = roots.data_root / "shape.npz"
    values = recording()
    if windowed:
        values = values.reshape(4, 5, 500).transpose(1, 0, 2)
    np.savez_compressed(source, data=values, sfreq=250)
    with np.load(source, allow_pickle=False) as z:
        file_type = type(z)
    original = file_type.__getitem__
    reads = []

    def track(self, key):
        if key == "data":
            reads.append(key)
        return original(self, key)

    monkeypatch.setattr(file_type, "__getitem__", track)
    result = roots.invoke("inspect_eeg", {"source": str(source)})
    assert result["n_channels"] == 4 and result["duration_seconds"] == 10
    assert len(reads) == (0 if windowed else 1)
