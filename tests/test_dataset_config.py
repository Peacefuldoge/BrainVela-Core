"""The multi-dataset CLI is portable and never needs another checkout."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from eeg_agent.reproducibility import sha256_file

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "datasets"
if str(SCRIPT) not in sys.path:
    sys.path.insert(0, str(SCRIPT))

datasets = importlib.import_module("preprocess_datasets")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("EEG_DATA_ROOT", raising=False)
    monkeypatch.delenv("EEG_TDBRAIN_INDEX", raising=False)


@pytest.fixture
def tdbrain(tmp_path):
    folder = tmp_path / "raw_data" / "TDBRAIN_Dataset_V3_1"
    folder.mkdir(parents=True)
    source = folder / "synthetic.bdf"
    source.write_bytes(b"synthetic discovery fixture")
    index = tmp_path / "index.csv"
    index.write_text(
        "TDBRAIN_ID,formal_status,task,bdf_relative_path\nsynthetic,MDD,restEC,synthetic.bdf\n",
        encoding="utf-8-sig",
    )
    return tmp_path, index, source


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["preprocess_datasets.py", *map(str, args)])
    return datasets.main()


def test_missing_configuration_reports_switch_and_environment(monkeypatch, capsys, tdbrain):
    root, _, _ = tdbrain
    for args, switch, env in [
        ([], "--data-root", "EEG_DATA_ROOT"),
        (["--data-root", root], "--tdbrain-index", "EEG_TDBRAIN_INDEX"),
        (
            ["--data-root", root, "--tdbrain-index", root / "absent.csv"],
            "--tdbrain-index",
            "EEG_TDBRAIN_INDEX",
        ),
    ]:
        with pytest.raises(SystemExit) as exit_info:
            invoke(monkeypatch, "--datasets", "TDBRAIN", "--dry-run", *args)
        assert exit_info.value.code == 2
        message = capsys.readouterr().err
        assert switch in message and env in message


def test_dry_run_reads_env_and_explicit_flags_win(monkeypatch, tdbrain, capsys):
    root, index, source = tdbrain
    before = {p: sha256_file(p) for p in (source, index)}
    monkeypatch.setenv("EEG_DATA_ROOT", str(root))
    monkeypatch.setenv("EEG_TDBRAIN_INDEX", str(index))
    assert invoke(monkeypatch, "--datasets", "TDBRAIN", "--dry-run") == 0
    assert "1 inputs" in capsys.readouterr().out
    monkeypatch.setenv("EEG_DATA_ROOT", str(root / "elsewhere"))
    monkeypatch.setenv("EEG_TDBRAIN_INDEX", str(root / "missing.csv"))
    assert (
        invoke(
            monkeypatch,
            "--data-root",
            root,
            "--tdbrain-index",
            index,
            "--datasets",
            "TDBRAIN",
            "--dry-run",
        )
        == 0
    )
    assert {p: sha256_file(p) for p in before} == before
    assert set(root.iterdir()) == {root / "raw_data", index}


def test_non_tdbrain_needs_no_index_and_records_none(tmp_path, monkeypatch):
    source = tmp_path / "raw_data/ds005505/sub-demo/eeg/sub-demo_task-RestingState_eeg.set"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"synthetic discovery fixture")
    monkeypatch.setenv("EEG_TDBRAIN_INDEX", str(tmp_path / "irrelevant.csv"))
    monkeypatch.setattr(datasets, "run_record", lambda *args: [(2.0, {"status": "OK"})])
    assert (
        invoke(
            monkeypatch, "--data-root", tmp_path, "--datasets", "HBN", "--output-base", tmp_path / "out"
        )
        == 0
    )
    config = next((tmp_path / "out").glob("*/preprocessing_config.json"))
    assert json.loads(config.read_text("utf-8"))["tdbrain_index"] is None


def synthetic_bdf(path):
    """Ten 1 s records of synthetic 24-bit signal, readable without an EDF writer."""
    labels = [
        "Fp1",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "FC3",
        "FCz",
        "FC4",
        "T7",
        "C3",
        "Cz",
        "C4",
        "T8",
        "CP3",
        "CPz",
        "CP4",
        "P7",
        "P3",
        "Pz",
        "P4",
        "P8",
        "O1",
        "Oz",
        "O2",
    ]

    def field(value, width):
        return str(value).encode("ascii").ljust(width, b" ")

    channel_count = len(labels)
    header = b"\xffBIOSEMI" + field("synthetic", 80) + field("demo", 80) + b"01.01.2612.00.00"
    header += field((channel_count + 1) * 256, 8) + field("24BIT", 44)
    header += field(10, 8) + field(1, 8) + field(channel_count, 4)
    header += b"".join(field(label, 16) for label in labels)
    for value, width in [
        ("", 80),
        ("uV", 8),
        (-8192, 8),
        (8192, 8),
        (-8388608, 8),
        (8388607, 8),
        ("", 80),
        (250, 8),
        ("", 32),
    ]:
        header += field(value, width) * channel_count
    samples = np.random.default_rng(112).normal(0, 5200, (10, channel_count, 250)).astype("<i4")
    path.write_bytes(header + samples.view("u1").reshape(-1, 4)[:, :3].tobytes())


def test_config_records_exact_index_digest_and_both_releases_use_index_labels(tdbrain, monkeypatch):
    root, index, source = tdbrain
    synthetic_bdf(source)
    other = root / "raw_data" / "TDBRAIN_Dataset_V3_2" / source.name
    other.parent.mkdir()
    other.write_bytes(source.read_bytes())
    before = {p: sha256_file(p) for p in (source, other, index)}
    assert (
        invoke(
            monkeypatch,
            "--data-root",
            root,
            "--tdbrain-index",
            index,
            "--datasets",
            "TDBRAIN",
            "TDBRAIN_V3_2",
            "--output-base",
            root / "out",
            "--smoke",
            "--layout",
            "native",
            "--window-seconds",
            "1",
            "2",
            "--ica-mode",
            "none",
        )
        == 0
    )
    config = next((root / "out").glob("*/preprocessing_config.json"))
    metadata = json.loads(config.read_text("utf-8"))
    assert metadata["tdbrain_index"] == str(index)
    assert metadata["tdbrain_index_sha256"] == before[index]
    results = json.loads((config.parent / "manifest.json").read_text("utf-8"))
    assert {(r["source"], r["window_seconds"]) for r in results} == {
        (str(file), seconds) for file in (source, other) for seconds in (1, 2)
    }
    for row in results:
        assert row["status"] == "OK"
        with np.load(row["file"], allow_pickle=False) as recording:
            assert recording["data"].shape == {1: (10, 26, 250), 2: (5, 26, 500)}[row["window_seconds"]]
            assert np.all(recording["diagnosis_labels"] == "MDD")
            assert str(recording["source_file"]) == row["source"]
    assert {p: sha256_file(p) for p in before} == before


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ("synthetic,MDD,other,synthetic.bdf", "task"),
        ("synthetic,unknown,restEC,synthetic.bdf", "formal_status"),
        (",MDD,restEC,synthetic.bdf", "TDBRAIN_ID"),
        ("synthetic,MDD,restEC,../other.bdf", "bdf_relative_path"),
        (r"synthetic,MDD,restEC,C:\tmp\other.bdf", "bdf_relative_path"),
        ("synthetic,MDD,restEC,/other.bdf", "bdf_relative_path"),
        ("synthetic,MDD,restEC,synthetic.npy", "bdf_relative_path"),
        ("synthetic,MDD,restEC,synthetic.bdf\nsynthetic,MDD,restEC,synthetic.bdf", "duplicate"),
    ],
)
def test_bad_index_rows_are_actionable(tdbrain, row, problem):
    root, index, _ = tdbrain
    index.write_text("TDBRAIN_ID,formal_status,task,bdf_relative_path\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        datasets.discover(root / "raw_data", index, ["TDBRAIN"])


def test_missing_csv_column_and_empty_index_report_schema(tdbrain):
    root, index, _ = tdbrain
    for header, message in [
        ("TDBRAIN_ID,formal_status,task\n", "bdf_relative_path"),
        ("TDBRAIN_ID,formal_status,task,bdf_relative_path\n", "empty|no rows"),
    ]:
        index.write_text(header)
        with pytest.raises(ValueError, match=message):
            datasets.discover(root / "raw_data", index, ["TDBRAIN"])


def test_example_index_is_usable_without_private_data(tmp_path):
    folder = tmp_path / "TDBRAIN_Dataset_V3_1"
    source = folder / "sub-demo01/ses-1/eeg/sub-demo01_ses-1_task-restEC_eeg.bdf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"synthetic discovery fixture")
    index = SCRIPT / "tdbrain_index.example.csv"
    records = datasets.discover(tmp_path, index, ["TDBRAIN"])
    assert records[0].source == source and not records[0].skip
    assert any(r.skip for r in records)


def test_modma_matrix_uses_stored_rate(tmp_path):
    from scipy.io import savemat

    source = tmp_path / "synthetic.mat"
    matrix = np.arange(129 * 50).reshape(129, 50)
    savemat(source, {"EEG": matrix, "samplingRate": 500})
    data, sfreq, _, info = datasets.modma.load_modma_mat(source)
    np.testing.assert_array_equal(matrix, data)
    assert sfreq == info["mat_sfreq"] == 500
    savemat(source, {"a01rest_2020mat": matrix, "samplingRate": 500, "Impedances_0": np.zeros((129, 1))})
    data, sfreq, _, info = datasets.modma.load_modma_mat(source)
    np.testing.assert_array_equal(matrix, data)
    assert info["mat_variable"] == "a01rest_2020mat"


def test_release_reader_rejects_fdt_redirected_by_set_header(tmp_path):
    from scipy.io import savemat

    source = tmp_path / "raw_data/ds005505/sub-demo/eeg/sub-demo_task-RestingState_eeg.set"
    source.parent.mkdir(parents=True)
    outside = tmp_path / "external.fdt"
    outside.write_bytes(bytes(2 * 20 * 4))
    savemat(
        source,
        {
            "EEG": {
                "data": str(outside),
                "nbchan": 2,
                "pnts": 20,
                "srate": 250,
                "trials": 1,
                "chanlocs": [],
                "event": [],
            }
        },
    )
    (record,) = datasets.discover(tmp_path / "raw_data", datasets=["HBN"])
    with pytest.raises(ValueError, match="companion"):
        datasets.prepare(record, tmp_path, 2.0)
