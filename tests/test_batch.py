"""Batch approval, discovery, and recovery use synthetic inputs only."""

import json
from pathlib import Path

import numpy as np
import pytest

from eeg_agent import batch
from eeg_agent.reproducibility import sha256_file
from eeg_agent.tools import EEGTools


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    tools = EEGTools(root, root / "output")
    source = root / "00.npz"
    np.savez(
        source,
        data=np.random.default_rng(12).normal(0, 5, (3, 1500)),
        sfreq=250.0,
        channel_names=["F3", "F4", "C3"],
    )
    return tools, source, {"source_dir": str(root), "preprocessing": {"use_ica": False}}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_outcome_uses_full_manifest_and_only_fixed_categories():
    manifest = {
        "files": {
            "private/S17": {"status": "requires_review", "error": "private",
                            "qc": {"issues": ["line_noise", "line_noise", "private"]}},
            "private/S18": {"status": "completed", "cache_hit": True},
            "private/S19": {"status": "failed", "error": "private"},
        },
        "skipped": [{"source": "private/S20", "reason": "private"}],
        "counts": {"failed": 99},
    }
    outcome = batch.batch_outcome(manifest)
    assert outcome["counts"] == {
        "completed": 1, "failed": 1, "pending": 0, "requires_review": 1, "skipped": 1,
    }
    assert outcome["review_issues"] == {"line_noise": 1}
    assert outcome["elapsed_ms"] is None and outcome["retained"] is None
    assert "private" not in json.dumps(outcome)


def test_mixed_directory_preview_matches_real_batch_and_agent(dataset):
    tools, source, args = dataset
    nested = source.parent / "nested"
    nested.mkdir()
    np.savez(nested / "windows.npz", data=np.zeros((2, 3, 500)), sfreq=250.0)
    np.savez(nested / "features.npz", features=np.ones((1, 3)))
    np.save(nested / "needs_rate.npy", np.zeros((3, 500)))
    np.savez(nested / "bad_rate.npz", data=np.zeros((3, 500)), sfreq=np.nan)
    (tools.output_root / "also_continuous.npz").write_bytes(source.read_bytes())
    before = {f: sha256_file(f) for f in source.parent.rglob("*") if f.is_file()}

    plan = batch.preview_batch(tools, **args, max_files=1)
    assert plan["n_files_discovered"] == 1
    assert plan["files"][0]["source"] == str(source)
    assert plan["files"][0]["source_sha256"] == before[source]
    assert plan["files"][0]["format"] == "npz"
    assert plan["preprocessing"]["window_seconds"] == 2
    assert not Path(plan["manifest_json"]).exists()
    skipped = {Path(row["source"]).name: row["reason"] for row in plan["skipped"]}
    assert "window" in skipped["windows.npz"].lower()
    assert "sfreq" in skipped["needs_rate.npy"]
    assert set(skipped) == {"windows.npz", "features.npz", "needs_rate.npy", "bad_rate.npz"}
    assert batch.preview_batch(tools, **args, recursive=False)["skipped"] == []
    with_rate = batch.preview_batch(
        tools, source_dir=str(source.parent), preprocessing={"input_sfreq": 250.0}
    )
    assert with_rate["n_files_discovered"] == 3

    result = batch.preprocess_dataset(
        tools,
        source_dir=str(source.parent),
        max_files=1,
        preprocessing=plan["preprocessing"],
        snapshot=plan["snapshot"],
    )
    assert result["completed"] == 1 and result["failed"] == 0
    assert result["manifest_json"] == plan["manifest_json"]
    manifest = read_json(result["manifest_json"])
    assert list(manifest["files"]) == [str(source)]
    assert manifest["snapshot"] == result["snapshot"] == plan["snapshot"]
    assert manifest["preprocessing"] == plan["preprocessing"]
    assert manifest["skipped"] == plan["skipped"]
    agent = tools.invoke("batch_preprocess", {**args, "max_files": 1})
    assert agent["completed"] == 1 and agent["first_files"][0]["cache_hit"]
    assert {f: sha256_file(f) for f in before} == before


def test_batch_rejects_out_of_root_sources_companions_and_events(dataset, tmp_path):
    tools, source, args = dataset
    for directory in [tmp_path, tools.output_root]:
        with pytest.raises(ValueError, match="root"):
            batch.preview_batch(tools, source_dir=str(directory), preprocessing={})
    outside = tmp_path / "outside.tsv"
    outside.write_text("events", encoding="utf-8")
    with pytest.raises(ValueError, match="root"):
        batch.preview_batch(
            tools, source_dir=args["source_dir"], preprocessing={"events_tsv": str(outside)}
        )
    (source.parent / "outside.vhdr").write_text("[Common Infos]\nDataFile=../outside.tsv\n")
    with pytest.raises(ValueError, match="root"):
        batch.preview_batch(tools, **args)


def test_no_implicit_current_directory_or_embedded_source(dataset, monkeypatch):
    tools, source, args = dataset
    monkeypatch.chdir(source.parent)
    with pytest.raises(ValueError, match="source_dir"):
        batch.preview_batch(tools, source_dir="", preprocessing={})
    with pytest.raises(ValueError, match="source"):
        batch.preview_batch(tools, source_dir=args["source_dir"], preprocessing={"source": str(source)})


def test_set_snapshot_covers_referenced_data_even_when_stem_differs(dataset):
    from scipy.io import savemat

    tools, source, args = dataset
    header = source.with_suffix(".set")
    data = source.parent / "renamed.fdt"
    data.write_bytes(np.zeros((3, 1500), dtype="<f4").tobytes())
    savemat(
        header,
        {
            "EEG": {
                "data": data.name,
                "nbchan": 3,
                "pnts": 1500,
                "srate": 250,
                "trials": 1,
                "chanlocs": [],
                "event": [],
            }
        },
    )
    plan = batch.preview_batch(tools, **args)
    assert str(header) in {row["source"] for row in plan["files"]}
    data.write_bytes(np.ones((3, 1500), dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="snapshot"):
        batch.preprocess_dataset(tools, **args, snapshot=plan["snapshot"])
    assert not Path(plan["manifest_json"]).exists()


def test_preflight_honors_limits_and_rejects_invalid_settings(dataset):
    tools, source, args = dataset
    np.savez_compressed(source.parent / "large.npz", data=np.zeros((3, 60_000)), sfreq=250.0)
    tools.max_source_mb = 1
    plan = batch.preview_batch(tools, **args)
    assert plan["n_files_discovered"] == 1 and "limit" in plan["skipped"][0]["reason"].lower()
    with pytest.raises(ValueError, match="max_files"):
        batch.preview_batch(tools, **args, max_files=0)
    tools.max_source_mb = 2
    with pytest.raises(ValueError, match="max_files"):
        batch.preview_batch(tools, **args, max_files=1)
    with pytest.raises(ValueError, match="16"):
        batch.preview_batch(
            tools, source_dir=str(source.parent), preprocessing={"window_seconds": 0.01}
        )


@pytest.mark.parametrize(
    "change",
    [
        "added",
        "removed",
        "replaced",
        "parameter",
        "recursive",
        "max_files",
        "continue_on_error",
        "events",
    ],
)
def test_stale_approval_stops_before_any_processing(dataset, change):
    tools, source, args = dataset
    events = source.with_suffix(".tsv")
    events.write_text("onset\tduration\n0\t6\n")
    args["preprocessing"]["events_tsv"] = str(events)
    plan = batch.preview_batch(tools, **args)
    if change == "added":
        source.with_name("added.npz").write_bytes(source.read_bytes())
    elif change == "removed":
        source.unlink()
    elif change == "replaced":
        np.savez(source, data=np.zeros((3, 1500)), sfreq=250.0, channel_names=["F3", "F4", "C3"])
    elif change == "events":
        events.write_text("onset\tduration\n0\t4\n")
    elif change == "parameter":
        args["preprocessing"]["window_seconds"] = 1
    else:
        args[change] = 5 if change == "max_files" else False
    with pytest.raises(ValueError, match="snapshot"):
        batch.preprocess_dataset(tools, **args, snapshot=plan["snapshot"])
    assert not Path(plan["manifest_json"]).exists()
    assert not (tools.output_root / "processed").exists()


def test_early_stop_and_retry_keep_full_manifest_and_progress(dataset, monkeypatch):
    tools, source, args = dataset
    paths = [source] + [source.with_name(f"{i:02}.npz") for i in range(1, 12)]
    for path in paths[1:]:
        path.write_bytes(source.read_bytes())
    before = {path: sha256_file(path) for path in paths}
    args["continue_on_error"] = False
    args["snapshot"] = batch.preview_batch(tools, **args)["snapshot"]
    original = tools.invoke

    def fail_second(name, params, **options):
        if params["source"] == str(paths[1]):
            raise OSError("temporary storage failure")
        return original(name, params, **options)

    monkeypatch.setattr(tools, "invoke", fail_second)
    events = []
    first = batch.preprocess_dataset(tools, **args, progress=events.append)
    assert (first["completed"], first["failed"], first["pending"]) == (1, 1, 10)
    assert first["status"] == "partial_failure"
    assert first["outcome"]["counts"]["pending"] == 10
    assert first["outcome"]["retained"] == 0
    assert len(first["first_files"]) == 10
    manifest = read_json(first["manifest_json"])
    assert len(manifest["files"]) == len(read_json(first["batch_metadata_json"])["recordings"]) == 12
    assert manifest["files"][str(paths[-1])]["status"] == "pending"
    assert "temporary storage failure" in manifest["files"][str(paths[1])]["error"]
    assert events[-1]["phase"] == "failed" and events[-1]["pending"] == 10
    assert events[-1]["manifest_json"] == first["manifest_json"]

    monkeypatch.setattr(tools, "invoke", original)
    events.clear()
    second = batch.preprocess_dataset(tools, **args, retry_failed=True, progress=events.append)
    assert (second["completed"], second["failed"], second["pending"]) == (12, 0, 0)
    assert second["job_id"] == first["job_id"]
    assert second["outcome"]["retained"] == 1
    assert second["outcome"]["elapsed_ms"] >= 0
    for run in (first, second):
        archived = read_json(run["archived_manifest_json"])
        assert batch.batch_outcome(archived) == run["outcome"]
    assert first["archived_manifest_json"] != second["archived_manifest_json"]
    assert read_json(first["archived_manifest_json"])["counts"] == manifest["counts"]
    assert read_json(first["archived_batch_metadata_json"])["counts"]["failed"] == 1
    assert read_json(second["archived_manifest_json"])["counts"]["completed"] == 12
    assert events[0]["index"] == 2 and events[0]["completed"] == 1
    assert events[-1]["total"] == events[-1]["completed"] == 12
    assert [row["file"] for row in events if row["phase"] == "started"] == list(map(str, paths[1:]))
    assert read_json(second["manifest_json"])["files"][str(source)] == manifest["files"][str(source)]
    assert {f: sha256_file(f) for f in before} == before


def test_retry_cannot_silently_switch_to_a_different_file_set(dataset):
    tools, source, args = dataset
    first = batch.preprocess_dataset(tools, **args)
    source.with_name("extra.npz").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="manifest|snapshot"):
        batch.preprocess_dataset(tools, **args, retry_failed=True)
    assert len(read_json(first["manifest_json"])["files"]) == 1


def test_no_eligible_files_returns_skips_but_cannot_claim_success(dataset):
    tools, source, args = dataset
    np.savez(source, data=np.zeros((1, 3, 500)), sfreq=250.0)
    plan = batch.preview_batch(tools, **args)
    assert plan["n_files_discovered"] == 0 and plan["skipped"]
    with pytest.raises(ValueError, match="continuous"):
        batch.preprocess_dataset(tools, **args, snapshot=plan["snapshot"])


def test_corrupt_files_are_skipped_alongside_valid_mat_and_fif(dataset):
    import mne
    from scipy.io import savemat

    tools, source, args = dataset
    with np.load(source) as file:
        raw = file["data"]
    recording = mne.io.RawArray(raw, mne.create_info(["F3", "F4", "C3"], 250, "eeg"), verbose=False)
    recording.save(source.with_name("demo_raw.fif"), verbose=False)
    savemat(source.with_name("continuous.mat"), {"data": raw, "sfreq": 250.0})
    savemat(source.with_name("windows.mat"), {"data": raw.reshape((3, 3, 500)), "sfreq": 250.0})
    source.with_name("broken.set").write_bytes(b"invalid synthetic EEGLAB file")
    source.with_name("broken.npz").write_bytes(b"invalid synthetic NPZ")
    plan = batch.preview_batch(tools, **args)
    assert {row["format"] for row in plan["files"]} == {"fif", "npz", "mat"}
    assert {Path(row["source"]).name for row in plan["skipped"]} == {
        "broken.set",
        "broken.npz",
        "windows.mat",
    }


def test_changed_input_during_processing_is_never_submitted(dataset):
    tools, source, args = dataset
    plan = batch.preview_batch(tools, **args)

    def change_file(event):
        if event["phase"] == "started":
            np.savez(source, data=np.zeros((3, 1500)), sfreq=250.0, channel_names=["F3", "F4", "C3"])

    result = batch.preprocess_dataset(tools, **args, snapshot=plan["snapshot"], progress=change_file)
    assert result["failed"] == 1 and "snapshot" in result["first_files"][0]["error"]
    assert not (tools.output_root / "processed").exists()


def test_interrupted_run_releases_lock_and_resumes_in_place(dataset):
    tools, source, args = dataset
    source.with_name("01.npz").write_bytes(source.read_bytes())
    plan = batch.preview_batch(tools, **args)

    def disconnect(event):
        if event["phase"] == "started":
            with pytest.raises(TimeoutError):
                batch.preprocess_dataset(tools, **args)
        if event["phase"] == "completed":
            raise ConnectionError("simulate a disconnected progress reader")

    with pytest.raises(ConnectionError):
        batch.preprocess_dataset(tools, **args, snapshot=plan["snapshot"], progress=disconnect)
    saved = read_json(plan["manifest_json"])
    assert saved["counts"] == {"completed": 1, "pending": 1, "failed": 0}
    events = []
    result = batch.preprocess_dataset(
        tools, **args, snapshot=plan["snapshot"], progress=events.append, retry_failed=True
    )
    assert result["completed"] == 2 and [e["index"] for e in events] == [2, 2]


@pytest.mark.parametrize(
    "problem", ["corrupt_output", "different_source", "invalid_manifest", "outside"]
)
def test_retry_rejects_invalid_completed_entries_and_full_rerun_restores_them(
    dataset, problem, tmp_path
):
    tools, source, args = dataset
    first = batch.preprocess_dataset(tools, **args)
    manifest = Path(first["manifest_json"])
    state = read_json(manifest)
    entry = state["files"][str(source)]
    if problem == "corrupt_output":
        Path(entry["output_npz"]).write_bytes(b"corrupt")
    elif problem == "different_source":
        provenance = Path(entry["provenance_json"])
        details = read_json(provenance)
        details["source_path"] = str(source.with_name("other.npz"))
        provenance.write_text(json.dumps(details), encoding="utf-8")
    elif problem == "invalid_manifest":
        state["files"] = []
    else:
        entry["output_npz"] = str(tmp_path / "elsewhere.npz")
    manifest.write_text(json.dumps(state), encoding="utf-8")
    before = sha256_file(manifest)
    with pytest.raises(ValueError, match="manifest|artifact|output root"):
        batch.preprocess_dataset(tools, **args, retry_failed=True)
    assert sha256_file(manifest) == before
    recovered = batch.preprocess_dataset(tools, **args)
    assert recovered["completed"] == 1 and Path(recovered["first_files"][0]["output_npz"]).is_file()


@pytest.mark.parametrize("cache", [True, False])
def test_each_worker_checks_the_approved_bundle_even_if_original_restored(dataset, monkeypatch, cache):
    tools, source, args = dataset
    args["preprocessing"]["use_cache"] = cache
    plan = batch.preview_batch(tools, **args)
    original = tools.invoke
    before = source.read_bytes()

    def transient_change(name, params, **options):
        if name != "preprocess_eeg":
            return original(name, params, **options)
        try:
            np.savez(
                source,
                data=np.random.default_rng(8).normal(0, 5, (3, 1500)),
                sfreq=250.0,
                channel_names=["F3", "F4", "C3"],
            )
            return original(name, params, **options)
        finally:
            source.write_bytes(before)

    monkeypatch.setattr(tools, "invoke", transient_change)
    result = batch.preprocess_dataset(tools, **args, snapshot=plan["snapshot"])
    assert source.read_bytes() == before
    assert result["failed"] == 1 and result["completed"] == 0
    assert "changed after approval" in result["first_files"][0]["error"]
    assert not list(tools.output_root.rglob("*_preprocessed.npz"))
