"""Integration contracts for unthinned input samples, local artifacts and Agent tools."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from eeg_agent import EEGTools
from eeg_agent.execution import execute_step, parse_plan
from eeg_agent.schema import Step, TransformArgs
from eeg_agent.transform_catalog import METHODS, transform_catalog
from eeg_agent.transforms import transform_info


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.parametrize("values", [np.arange(512) / 192, np.arange(2069) + 84174.0])
def test_linear_detrend_roundoff_does_not_generate_modes(values):
    from eeg_agent import transform_signal

    with pytest.raises(ValueError, match="极值点不足"):
        transform_signal(values, 192, method="emd", detrend="linear")
    r = transform_signal(values, 192, detrend="linear")
    assert not r["arrays"]["signal"].any()
    assert not r["arrays"]["amplitude_uv"].any()
    np.testing.assert_array_equal(r["arrays"]["original_uv"], values)
    tiny = transform_signal(values + 1.0e-7 * np.sin(np.arange(len(values))), 192, detrend="linear")
    assert tiny["arrays"]["amplitude_uv"].max() > 4e-8


def test_in_memory_api_validates_options_and_preserves_dc():
    from eeg_agent import (
        compare_transforms,
        get_transform_catalog,
        transform_info,
        transform_signal,
    )

    assert (
        len(get_transform_catalog()) == 11
        and callable(compare_transforms)
        and callable(transform_info)
    )
    values = np.full(512, 50.0) + np.sin(np.arange(512))
    r = transform_signal(values, np.int32(200))
    assert any("直流偏移" in w for w in r["warnings"])
    np.testing.assert_array_equal(values, r["arrays"]["signal"])
    with pytest.raises(ValueError):
        transform_signal(values, True)
    with pytest.raises(ValueError, match="start_sec"):
        transform_signal(values, 200, start_sec=1)


@pytest.fixture
def env(tmp_path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    tools = EEGTools(folder, tmp_path / "outputs")
    t = np.arange(2400) / 200
    values = np.stack([2 * np.cos(2 * np.pi * 11 * t), 6 * np.sin(2 * np.pi * 17 * t) + 2000])
    file = folder / "wave.npz"
    np.savez_compressed(
        file, data=values.T / 1e6, data_unit="V", sfreq=200, channel_names=["Cz", "Pz"]
    )
    return tools, file, values


def test_transform_uses_original_samples_across_preview_boundaries(env):
    tools, file, values = env
    before = sha(file)
    result = tools.invoke(
        "transform_eeg",
        {
            "source": str(file),
            "channel": "Pz",
            "start_sec": 9.5,
            "duration_sec": 2,
            "detrend": "constant",
            "mat_unit": "mV",
            "n_fft": 800,
        },
    )
    assert result["start_sample"] == 1900 and result["stop_sample"] == 2300
    assert result["method"] == "fft" and result["source_unit"] == "V"
    assert "output_npz" not in result and "data" not in result and "arrays" not in result
    npz = result["transform_npz"]
    with np.load(npz, allow_pickle=False) as data:
        np.testing.assert_allclose(data["original_uv"], values[1, 1900:2300])
        assert data["freq_hz"][data["amplitude_uv"].argmax()] == 17
        assert data["amplitude_uv"].max() == pytest.approx(6)
        exported = np.loadtxt(result["output_csv"], delimiter=",", skiprows=1)
        np.testing.assert_allclose(exported[:, 1], data["amplitude_uv"])
    manifest = json.loads(Path(result["summary_json"]).read_text(encoding="utf-8"))
    assert manifest["input_files"][0]["sha256"] == before == sha(file)
    assert manifest["parameters"]["window_type"] == "boxcar"
    assert str(file) not in json.dumps(manifest)
    for key, digest in result["artifact_sha256"].items():
        assert sha(result[key]) == digest
    with pytest.raises(ValueError):
        tools.invoke("transform_eeg", {"source": npz})


def test_window_selection_and_partial_tail(env):
    tools, file, values = env
    file = tools.data_root / "epochs.npz"
    epochs = values.reshape(2, 6, 400).transpose(1, 0, 2)
    np.savez_compressed(
        file,
        data=np.asfortranarray(epochs / 1000),
        data_unit="mV",
        sfreq=200,
        channel_names=["Fz", "FCz"],
        window_start_sec=np.arange(6) * 2,
        window_end_sec=np.arange(6) * 2 + 2,
    )
    head = transform_info(tools, file)
    assert head["kind"] == "windowed" and head["n_windows"] == 6 and head["n_samples"] == 400
    r = tools.invoke(
        "transform_eeg",
        {"source": str(file), "window": 3, "start_sec": 0.25, "duration_sec": 10, "channel": "FCz"},
    )
    assert r["n_samples"] == 350 and r["window"] == 3 and any("末尾" in w for w in r["warnings"])
    with np.load(r["transform_npz"]) as data:
        np.testing.assert_allclose(data["signal"], epochs[3, 1, 50:])
    with pytest.raises(ValueError):
        tools.invoke("transform_eeg", {"source": str(file), "window": 6})


@pytest.mark.parametrize(
    "params",
    [
        {"method": "fft", "wavelet": "db2"},
        {"method": "emd", "trials": 2},
        {"channel": "missing"},
        {"method": "hht", "trials": 8},
        {"method": "hilbert", "frequency_bins": 1},
        {"method": "fft", "n_fft": 399},
        {"method": "stft", "overlap": 1.0},
        {"window": 1},
        {"method": "cwt", "wavelet": "db4"},
        {"method": "dwt", "wavelet": "cmor1.0-1.0"},
        {"start_sec": 11.99},
        {"duration_sec": 0.1},
        {"method": "wpd", "level": 2, "node_index": 4},
        {"method": "stft", "window_samples": 128},
        {"sample_count": 128},
        {"duration_sec": True},
        {"channel": ""},
        {"method": "hht", "decomposition": "ceemdan", "trials": 65},
        {"method": "ceemdan", "noise_ratio": 0},
        {"method": "fft", "n_fft": False},
    ],
)
def test_bad_requests_publish_nothing(env, params):
    tools, file, _ = env
    with pytest.raises(ValueError):
        tools.invoke("transform_eeg", dict(source=str(file), **params))
    assert not list(tools.output_root.rglob("coefficients.npz"))


@pytest.mark.parametrize("method", METHODS)
def test_sample_domain_is_calibration_free(env, method):
    tools, _, values = env
    path = tools.data_root / "lab_still.txt"
    x = np.round(values[0] * 100 + 60000)
    np.savetxt(path, np.stack([x, x, x], axis=1), fmt="%d")
    before = sha(path)
    opts = {
        "source": str(path),
        "method": method,
        "start_sample": 120,
        "sample_count": 600,
        "channel": "列2",
    }
    result = tools.invoke("transform_eeg", opts)
    assert result["kind"] == "counts" and result["sfreq"] is None and result["start_sec"] is None
    metadata = Path(result["summary_json"]).read_text(encoding="utf-8")
    assert not any(
        s in metadata for s in ("Hz", "µV", "_uv", "_hz", "(s)", "_seconds", "edge_margin_s ")
    )
    with np.load(result["transform_npz"]) as data:
        np.testing.assert_allclose(data["original_counts"], x[120:720])
        np.testing.assert_array_equal(data["time_samples"], np.arange(600))
    assert sha(path) == before
    with pytest.raises(ValueError):
        tools.invoke("transform_eeg", dict(opts, input_sfreq=1.0))


def test_comparison_rejects_tampering_and_mismatched_domain(env):
    tools, path, _values = env
    a, b = [
        tools.invoke("transform_eeg", {"source": str(path), "channel": c, "detrend": "constant"})
        for c in ("Cz", "Pz")
    ]
    refs = {"left": a["transform_ref"], "right": b["transform_ref"]}
    delta = tools.invoke("compare_transforms", refs)
    assert delta["comparable"] and delta["metrics"][1]["delta"] == pytest.approx(8)
    c = tools.invoke("transform_eeg", {"source": str(path), "channel": "Pz", "window_type": "hann"})
    mismatch = tools.invoke("compare_transforms", dict(refs, right=c["transform_ref"]))
    assert not mismatch["comparable"] and all(x["delta"] is None for x in mismatch["metrics"])
    txt = tools.data_root / "test_still.txt"
    np.savetxt(txt, np.stack([np.arange(128)] * 3, axis=1), fmt="%d")
    d = tools.invoke("transform_eeg", {"source": str(txt)})
    with pytest.raises(ValueError, match="未标定"):
        tools.invoke("compare_transforms", dict(refs, right=d["transform_ref"]))
    with pytest.raises(ValueError):
        tools.invoke("compare_transforms", dict(refs, left=str(path)))
    Path(b["transform_npz"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="改变"):
        tools.invoke("compare_transforms", refs)
    Path(a["summary_json"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="更改"):
        tools.invoke("compare_transforms", refs)


def test_agent_resolves_tools_settings_and_chained_comparison(env):
    tools, _, values = env
    path = tools.data_root / "raw.npy"
    np.save(path, values.T / 1000)
    names = {t["function"]["name"] for t in tools.openai_schemas()}
    assert names.issuperset({"transform_eeg", "compare_transforms"})
    spec = transform_catalog()
    assert len(spec) == 11
    for method in spec:
        args = TransformArgs(source=str(path), method=method["method"])
        for f in method["fields"]:
            if not f.get("when"):
                assert getattr(args, f["name"]) == f["default"]
    steps = parse_plan(
        {
            "steps": [
                {
                    "id": "E1",
                    "tool": "transform_eeg",
                    "args": {"source": "$input", "method": "fft", "channel": "F3"},
                },
                {
                    "id": "E2",
                    "tool": "transform_eeg",
                    "args": {"source": "$input", "method": "fft", "channel": "F4"},
                },
                {
                    "id": "E3",
                    "tool": "compare_transforms",
                    "depends_on": ["E1", "E2"],
                    "args": {"left": "$E1.transform_ref", "right": "$E2.transform_ref"},
                },
            ]
        }
    )
    state = {
        "input_path": str(path),
        "input_settings": {"input_sfreq": 200, "input_channels": ["F3", "F4"], "mat_unit": "mV"},
        "latest_npz": "earlier-eeg.npz",
    }
    for step in steps:
        state.update(execute_step(Step(**step), state, tools))
        assert state["error"] is None
    assert state["latest_npz"] == "earlier-eeg.npz"
    assert state["evidence"]["E3"]["comparable"]
    with np.load(state["evidence"]["E1"]["transform_npz"]) as data:
        np.testing.assert_allclose(data["signal"], values[0, :400])
    assert "wavelet" not in state["trace"][0]["arguments"]


def test_long_model_summary_keeps_late_transform_comparison():
    from eeg_agent.model import _summary_message

    transform = {
        "method": "wpd",
        "channel": "Fz",
        "transform_ref": "local",
        "effective": {"node_paths": ["aaaaaa"] * 512},
        "summary": {"分解层数": 6},
        "warnings": ["注意边缘效应"],
        "summary_json": "transform.json",
    }
    evidence = {f"E{n}": transform for n in range(1, 12)}
    evidence["E12"] = {"metrics": [{"label": "示例差值", "delta": 2}], "comparable": True}
    payload = {
        "task": "比较",
        "status": "completed",
        "error": None,
        "evidence": evidence,
        "trace": [{"tool": "transform_eeg", "result": transform, "status": "ok"}] * 8,
    }
    for extra in ("", "x" * 100000):
        payload["task"] = "比较" + extra
        message = _summary_message(payload)
        assert len(message) <= 25000
        summary = json.loads(message)
        assert summary["evidence"]["E12"] == evidence["E12"]
        assert summary["evidence"]["E11"]["summary"] == transform["summary"]
        assert "result" not in summary["trace"][0]
    assert "node_paths" in evidence["E1"]["effective"]


def test_changed_input_is_not_published(env, monkeypatch):
    from eeg_agent import transforms

    tools, path, _ = env
    original = transforms._compute

    def replaced(*args):
        result = original(*args)
        path.write_bytes(b"replacement")
        return result

    monkeypatch.setattr(transforms, "_compute", replaced)
    with pytest.raises(ValueError, match="发生变化"):
        tools.invoke("transform_eeg", {"source": str(path)})
    assert not list(tools.output_root.rglob("coefficients.npz"))


def test_qc_summary_preserves_late_citations_and_flat_channel():
    from eeg_agent.model import _summary_message

    qc = {
        "flagged_channel_indices": list(range(129)),
        "channels": [
            {"name": f"EEG{i+1}", "issues": ["flat" if i == 128 else "high"], "details": "x"*200}
            for i in range(129)
        ],
    }
    payload = dict(task="QC", status="completed", error=None, trace=[{"result": qc}],
                   evidence={"E1": qc, "E2": {"citations": ["source"]}})
    text = _summary_message(payload)
    assert len(text) < 4000
    evidence = json.loads(text)["evidence"]
    assert evidence["E1"]["issue_examples"]["flat"] == ["EEG129"]
    assert evidence["E1"]["issue_counts"]["high"] == 128
    assert evidence["E2"]["citations"] == ["source"]
    assert len(qc["channels"]) == 129
