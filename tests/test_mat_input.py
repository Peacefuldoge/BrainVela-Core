import numpy as np
import pytest
from scipy.io import savemat

from eeg_agent import EEGTools
from eeg_agent.preview import inspect_numeric, signal_preview
from eeg_universal import load_raw


@pytest.mark.parametrize("key", ["samplingRate", "sfreq", "srate"])
def test_matrix_mat_shared_readers(tmp_path, key):
    path = tmp_path / "matrix.mat"
    data = np.arange(129 * 1024, dtype=float).reshape(129, 1024)
    savemat(
        path,
        {"EEG": data, key: 100, "Impedances_0": np.zeros((129, 1))},
        do_compression=True,
    )
    tools = EEGTools(tmp_path, tmp_path / "out")
    info = tools.invoke("inspect_eeg", {"source": str(path)})
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    serializer = JsonPlusSerializer()
    assert serializer.loads_typed(serializer.dumps_typed(info)) == info
    assert info["shape"] == [129, 1024] and info["sfreq"] == 100
    assert info["channels_assumed"] and info["duration_seconds"] == 10.24
    view = signal_preview(tools, path, window=1, channels=["EEG129"])
    np.testing.assert_array_equal(view["traces"][0], data[-1, 1000:])
    assert view["channels_assumed"] and view["unit_assumed"]
    with pytest.raises(ValueError, match="limit"):
        inspect_numeric(tools, path, max_uncompressed_bytes=data.nbytes - 1)


@pytest.mark.parametrize("rate", [None, -1, np.nan, [128, 256], "250"])
def test_matrix_rate_override_and_axis(tmp_path, rate):
    path = tmp_path / "matrix.mat"
    data = np.arange(80).reshape(40, 2)
    savemat(path, {"EEG": data, **({} if rate is None else {"samplingRate": rate})})
    with pytest.raises(ValueError, match="sfreq"):
        load_raw(path)
    inputs = {"input_sfreq": 100, "input_channels": ["A", "B"], "mat_unit": "mV"}
    with load_raw(path, **inputs) as raw:
        np.testing.assert_allclose(raw.get_data(), data.T * 1e-3)
    tools = EEGTools(tmp_path, tmp_path / "out")
    view = signal_preview(tools, path, **inputs)
    np.testing.assert_allclose(view["traces"], data.T * 1e3)


def test_modma_original_variable_requires_one_matching_matrix(tmp_path):
    path = tmp_path / "release.mat"
    data = np.arange(129 * 150).reshape(129, 150)
    fields = {"a01rest_2020mat": data, "samplingRate": 250, "Impedances_0": np.zeros((129, 1))}
    savemat(path, fields)
    tools = EEGTools(tmp_path, tmp_path / "out")
    with load_raw(path) as raw:
        np.testing.assert_allclose(raw.get_data(), data * 1e-6)
    np.testing.assert_array_equal(signal_preview(tools, path)["traces"], data[:8])
    savemat(path, {**fields, "a02rest_2020mat": data})
    with pytest.raises(ValueError, match="MAT"):
        load_raw(path)
    savemat(path, {"a01rest_2020mat": data, "samplingRate": 250})
    with pytest.raises(ValueError, match="MAT"):
        load_raw(path)


def test_conflicting_rates_require_explicit_choice(tmp_path):
    path = tmp_path / "ambiguous.mat"
    savemat(path, {"EEG": np.ones((2, 20)), "samplingRate": 256, "sfreq": 128})
    with pytest.raises(ValueError, match="input_sfreq"):
        load_raw(path)
    with load_raw(path, input_sfreq=256) as raw:
        assert raw.info["sfreq"] == 256


def test_mat_struct_and_single_channel_matrix(tmp_path):
    path = tmp_path / "record.mat"
    data = np.arange(200).reshape(2, 100)
    savemat(
        path,
        {
            "EEG": {
                "data": data,
                "srate": 128,
                "chanlocs": [{"labels": "F3"}, {"labels": "F4"}],
            }
        },
    )
    with load_raw(path) as raw:
        assert raw.ch_names == ["F3", "F4"] and raw.info["sfreq"] == 128
    savemat(path, {"data": data[:1], "samplingRate": 256})
    with load_raw(path) as raw:
        assert raw.get_data().shape == (1, 100) and raw.info["sfreq"] == 256
