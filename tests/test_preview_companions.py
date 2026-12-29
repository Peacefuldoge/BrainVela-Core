"""Synthetic continuous EEGLAB and BrainVision bundles for the preview API."""

import hashlib
import json
import struct
from pathlib import Path

import mne
import numpy as np
import pytest
from scipy.io import savemat

from eeg_agent.preview import signal_preview
from eeg_agent.tools import EEGTools


def _counts(n=3008):
    # Two labelled EEG channels and an auxiliary channel, normally 23.5 s at 128 Hz.
    i = np.arange(n)
    return np.stack([i % 67 - 33, i + 5000, (i * 13) % 103 - 51])


def make_brainvision(folder, *, data_name="linked.eeg", marker_name="linked.vmrk", n_samples=3008):
    """Write multiplexed int16 samples with per-channel unit/resolution factors."""
    header = Path(folder) / "record.vhdr"
    header.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "[Common Infos]\nCodepage=UTF-8\n"
        f"DataFile={data_name}\nMarkerFile={marker_name}\n"
        "DataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        "NumberOfChannels=3\nSamplingInterval=7812.5\n"
        "[Binary Infos]\nBinaryFormat=INT_16\n[Channel Infos]\n"
        "Ch1=Fz,,0.5,uV\nCh2=HEOGL,,1,uV\nCh3=Cz,,0.002,mV\n",
        encoding="utf-8",
    )
    (header.parent / marker_name).write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n"
        f"[Common Infos]\nCodepage=UTF-8\nDataFile={data_name}\n"
        "[Marker Infos]\nMk1=Stimulus,S  1,129,1,0\n",
        encoding="utf-8",
    )
    counts = _counts(n_samples)
    counts.T.astype("<i2").tofile(header.parent / data_name)
    return header, counts[[0, 2]] * np.array([[0.5], [2.0]])


def make_eeglab(folder, *, data_name="linked.fdt", embedded=False, nested=True):
    """Create a real SET structure with typed EEG and non-EEG channels."""
    header = Path(folder) / "record.set"
    values = _counts().astype("<f4") / 4
    if not embedded:
        values.T.tofile(header.parent / data_name)
    fields = {
        "data": values if embedded else data_name,
        "srate": 128.0,
        "trials": 1,
        "nbchan": values.shape[0],
        "pnts": values.shape[1],
        "chanlocs": np.array(
            [("Fz", "EEG"), ("Eye", "EOG"), ("Cz", "EEG")],
            dtype=[("labels", "O"), ("type", "O")],
        ),
    }
    savemat(header, {"EEG": fields} if nested else fields, appendmat=False)
    return header, values[[0, 2]]


@pytest.fixture
def tools(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    return EEGTools(root, tmp_path / "out")


@pytest.fixture
def check_sources():
    digests = {}

    def remember(folder):
        for path in folder.rglob("*"):
            if path.is_file():
                digests[path] = hashlib.sha256(path.read_bytes()).digest()

    yield remember
    for path, expected in digests.items():
        assert hashlib.sha256(path.read_bytes()).digest() == expected, path


@pytest.mark.parametrize("make", [make_eeglab, make_brainvision])
def test_companion_preview_reads_one_interval_in_microvolts(
    tools, make, check_sources, monkeypatch
):
    source, uv = make(tools.data_root)
    check_sources(tools.data_root)
    calls = []
    original = mne.io.BaseRaw.get_data

    def observed(raw, *args, **kwargs):
        calls.append((raw.preload, kwargs["start"], kwargs["stop"]))
        return original(raw, *args, **kwargs)

    monkeypatch.setattr(mne.io.BaseRaw, "get_data", observed)
    view = signal_preview(tools, source, window=1, channels=["Cz", "Fz"], zoom=2, offset=1)
    json.dumps(view, allow_nan=False)
    assert calls == [(False, 1280, 2560)]
    assert view["source_unit"] == "V" and view["unit"] == "µV"
    assert view["channels"] == ["Fz", "Cz"] and view["selected_channels"] == ["Cz", "Fz"]
    assert view["kind"] == "continuous" and view["time_source"] == "continuous"
    assert view["window_indices"] == [1] and view["n_windows"] == 3
    assert (view["window_start_sec"], view["window_end_sec"]) == (10, 20)
    assert view["sample_indices"] == list(range(640, 1280))
    np.testing.assert_allclose(view["time_sec"], np.arange(640, 1280) / 128)
    np.testing.assert_allclose(view["traces"], uv[::-1, 1920:2560])
    np.testing.assert_allclose(view["ptp_uv"], np.ptp(uv[::-1, 1280:2560], axis=1))
    np.testing.assert_allclose(view["rms_uv"], np.sqrt(np.mean(uv[:, 1280:2560] ** 2, axis=1)))
    tail = signal_preview(tools, source, window=2)
    assert calls[-1] == (False, 2560, 3008)
    assert tail["window_end_sec"] == tail["recording_seconds"] == 23.5
    np.testing.assert_allclose(tail["traces"], uv[:, 2560:])


@pytest.mark.parametrize("nested", [True, False])
def test_embedded_eeglab_reports_full_read_even_when_mne_defers_it(tools, check_sources, nested):
    source, uv = make_eeglab(tools.data_root, embedded=True, nested=nested)
    check_sources(tools.data_root)
    view = signal_preview(tools, source, window=2)
    assert any("内嵌" in warning and "完整" in warning for warning in view["warnings"])
    np.testing.assert_allclose(view["traces"], uv[:, 2560:])


@pytest.mark.parametrize(
    "make,options,reader",
    [
        (make_eeglab, {"data_name": "../other.fdt"}, "read_raw_eeglab"),
        (make_brainvision, {"data_name": "../other.eeg"}, "read_raw_brainvision"),
        (make_brainvision, {"marker_name": "../other.vmrk"}, "read_raw_brainvision"),
    ],
)
@pytest.mark.parametrize("upload", [False, True])
def test_preview_validates_companions_before_mne(
    tools, check_sources, monkeypatch, make, options, reader, upload
):
    folder = tools.output_root / "uploads" / "one" if upload else tools.data_root
    folder.mkdir(parents=True, exist_ok=True)
    source, _ = make(folder, **options)
    check_sources(folder.parent)
    monkeypatch.setattr(mne.io, reader, lambda *a, **kw: pytest.fail("opened unvalidated bundle"))
    with pytest.raises(ValueError, match="companion"):
        signal_preview(tools, source)


@pytest.mark.parametrize("unit,factor", [("uV", 1), ("mV", 1e3), ("V", 1e6)])
def test_struct_mat_preserves_source_units_and_names(tools, check_sources, unit, factor):
    path = tools.data_root / "nested.mat"
    uv = _counts()[[0, 2]]
    eeg = {
        "data": uv / factor,
        "srate": 128,
        "chanlocs": [{"labels": "Fz"}, {"labels": "Cz"}],
    }
    savemat(path, {"EEG": eeg}, do_compression=True)
    check_sources(tools.data_root)
    view = signal_preview(tools, path, mat_unit=unit, window=2)
    assert view["source_unit"] == unit and view["unit_assumed"]
    assert view["channels"] == ["Fz", "Cz"] and not view["channels_assumed"]
    assert view["window_start_sec"] == 20 and view["recording_seconds"] == 23.5
    assert any("完整" in warning for warning in view["warnings"])
    np.testing.assert_allclose(view["traces"], uv[:, 2560:])


def test_struct_mat_overrides_and_generated_labels(tools, check_sources):
    path = tools.data_root / "anonymous.mat"
    samples = _counts()[[0, 2]]
    savemat(path, {"EEG": {"data": samples, "srate": 128}})
    check_sources(tools.data_root)
    view = signal_preview(tools, path)
    assert view["channels"] == ["EEG1", "EEG2"] and view["channels_assumed"]
    named = signal_preview(tools, path, input_channels=["L", "R"], input_sfreq=250)
    assert named["channels"] == ["L", "R"] and not named["channels_assumed"]
    assert named["sfreq"] == 250 and named["n_windows"] == 2
    with pytest.raises(ValueError, match="单位|unit"):
        signal_preview(tools, path, mat_unit="g")


def test_struct_mat_compressed_over_limit(tools, check_sources):
    path = tools.data_root / "compressed.mat"
    savemat(path, {"EEG": {"data": np.zeros((2, 72000)), "srate": 128}}, do_compression=True)
    check_sources(tools.data_root)
    tools.max_source_mb = 1
    assert path.stat().st_size < 1024**2
    with pytest.raises(ValueError, match="limit"):
        signal_preview(tools, path)


@pytest.mark.parametrize(
    "n,capacity,segments",
    [
        (3008, 1536, [768, 768, 768, 704]),  # six seconds at 128 Hz
        (1537, 1538, [768, 769]),  # the last sample fits in the previous segment
        (1537, 1536, [640, 640, 257]),  # choose five seconds for the whole record
    ],
)
def test_mne_segments_use_longest_safe_whole_seconds(
    tools, check_sources, monkeypatch, n, capacity, segments
):
    from eeg_agent import preview

    source, uv = make_brainvision(tools.data_root, n_samples=n)
    check_sources(tools.data_root)
    monkeypatch.setattr(preview, "_MAX_WINDOW_VALUES", capacity)
    start = 0
    for i, size in enumerate(segments):
        view = signal_preview(tools, source, window=i)
        assert view["n_windows"] == len(segments)
        assert view["samples_per_window"] == size and size * 2 <= capacity
        assert view["window_start_sec"] == start / 128
        assert view["window_end_sec"] == (start + size) / 128
        assert any(f"{segments[0] // 128} 秒" in msg for msg in view["warnings"])
        np.testing.assert_allclose(view["traces"], uv[:, start : start + size])
        start += size
    assert start == n


def test_mne_refuses_a_limit_below_one_second(tools, check_sources, monkeypatch):
    from eeg_agent import preview

    path, _ = make_brainvision(tools.data_root)
    check_sources(tools.data_root)
    monkeypatch.setattr(preview, "_MAX_WINDOW_VALUES", 255)
    with pytest.raises(ValueError, match="limit"):
        signal_preview(tools, path)


def test_struct_mat_retypes_auxiliary_and_scales_only_once(tools, check_sources):
    path = tools.data_root / "ocular.mat"
    eeg = {
        "data": _counts() / 1000,
        "srate": 128,
        "chanlocs": [{"labels": name} for name in ("C3", "VEOG", "C4")],
    }
    savemat(path, {"EEG": eeg})
    check_sources(tools.data_root)
    view = signal_preview(tools, path, mat_unit="mV", window=2)
    assert view["channels"] == ["C3", "C4"]
    np.testing.assert_allclose(view["traces"], _counts()[[0, 2], 2560:])


@pytest.mark.parametrize(
    "make,filename", [(make_eeglab, "linked.fdt"), (make_brainvision, "linked.eeg")]
)
def test_truncated_binary_is_rejected_before_partial_preview(tools, check_sources, make, filename):
    path, _ = make(tools.data_root)
    samples = path.parent / filename
    samples.write_bytes(samples.read_bytes()[:-1])
    check_sources(tools.data_root)
    with pytest.raises(ValueError, match="字节"):
        signal_preview(tools, path)


def make_egi(folder, *, version=4, bits=0, value_range=0):
    """Write EGI Simple Binary frames with two electrodes and one trigger."""
    source = Path(folder) / "record.raw"
    uv = _counts()[[0, 2]]
    frames = np.vstack([uv, np.zeros(uv.shape[1])])
    frames[-1, [129, 2070]] = 1
    header = struct.pack(
        ">i6hi5hih", version, 2026, 1, 2, 10, 0, 0, 0, 128, 2, 1, bits, value_range, uv.shape[1], 1
    )
    dtype = {2: ">i2", 4: ">f4", 6: ">f8"}[version]
    source.write_bytes(header + b"stim" + frames.T.astype(dtype).tobytes())
    return source, uv


@pytest.mark.parametrize(
    "version,bits,value_range",
    [(2, 16, 0), (4, 0, 0), (6, 0, 1), (2, 16, 2)],
)
def test_egi_event_channel_is_excluded_and_scale_is_explicit(
    tools, check_sources, version, bits, value_range
):
    from eeg_agent.egi import check_egi

    path, counts = make_egi(tools.data_root, version=version, bits=bits, value_range=value_range)
    check_sources(tools.data_root)
    meta = check_egi(path)
    assert (meta["sfreq"], meta["n_channels"], meta["n_samples"], meta["n_events"]) == (
        128, 2, 3008, 1,
    )
    assumed = not (bits and value_range)
    view = signal_preview(tools, path, window=2)
    assert view["channels"] == ["E1", "E2"]
    assert view["channels_assumed"]
    assert view["source_unit"] == "V" and view["unit"] == "µV"
    assert view["unit_assumed"] is meta["unit_assumed"] is assumed
    assert any("量程" in w and "1 µV" in w for w in view["warnings"]) is assumed
    scale = 1.0 if assumed else 1e6 * value_range / (2**bits)
    np.testing.assert_allclose(view["traces"], counts[:, 2560:] * scale)


@pytest.mark.parametrize("kind", ["short", "segmented", "truncated", "negative", "events"])
def test_bad_egi_header_rejected_before_reader(tools, check_sources, monkeypatch, kind):
    source, _ = make_egi(tools.data_root)
    payload = bytearray(source.read_bytes())
    if kind == "short":
        payload = payload[:30]
    elif kind == "segmented":
        struct.pack_into(">i", payload, 0, 5)
    elif kind == "truncated":
        payload.pop()
    elif kind == "negative":
        struct.pack_into(">h", payload, 22, -2)
    else:
        struct.pack_into(">ih", payload, 30, 10000000, 8)
    source.write_bytes(payload)
    check_sources(tools.data_root)
    monkeypatch.setattr(mne.io, "read_raw_egi", lambda *a, **kw: pytest.fail("unvalidated EGI"))
    with pytest.raises(ValueError, match="limit" if kind == "events" else "EGI"):
        signal_preview(tools, source)


def test_egi_without_triggers_can_be_previewed(tools, check_sources):
    path = tools.data_root / "eventless.raw"
    values = _counts(128)[:2]
    header = struct.pack(">i6hi5hih", 4, 2026, 1, 2, 10, 0, 0, 0, 128, 2, 1, 0, 0, 128, 0)
    path.write_bytes(header + values.T.astype(">f4").tobytes())
    check_sources(tools.data_root)
    view = signal_preview(tools, path)
    assert view["channels"] == ["E1", "E2"]
    np.testing.assert_allclose(view["traces"], values)
